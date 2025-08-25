-- 创建索引（在运行查询前执行）
CREATE INDEX IF NOT EXISTS idx_icustays_first_careunit ON mimiciv_icu.icustays (first_careunit);
CREATE INDEX IF NOT EXISTS idx_diagnoses_icd_hadm_id ON mimiciv_hosp.diagnoses_icd (hadm_id);
CREATE INDEX IF NOT EXISTS idx_labevents_hadm_item_charttime ON mimiciv_hosp.labevents (hadm_id, itemid, charttime);
CREATE INDEX IF NOT EXISTS idx_chartevents_hadm_item_charttime ON mimiciv_icu.chartevents (hadm_id, itemid, charttime);
CREATE INDEX IF NOT EXISTS idx_inputevents_hadm_item_starttime ON mimiciv_icu.inputevents (hadm_id, itemid, starttime);
CREATE INDEX IF NOT EXISTS idx_admissions_hadm_id ON mimiciv_hosp.admissions (hadm_id);
CREATE INDEX IF NOT EXISTS idx_patients_subject_id ON mimiciv_hosp.patients (subject_id);
CREATE INDEX IF NOT EXISTS idx_icustays_hadm_id ON mimiciv_icu.icustays (hadm_id);
CREATE INDEX IF NOT EXISTS idx_procedures_icd_hadm_id ON mimiciv_hosp.procedures_icd (hadm_id);

-- 步骤1: 筛选入住CMED ICU的心力衰竭患者
DROP TABLE IF EXISTS icu_hf_cohort;
CREATE  TABLE icu_hf_cohort AS
SELECT 
  adm.hadm_id,
	icu.stay_id,
  adm.subject_id,
  adm.admittime,
  adm.dischtime,
  pat.gender,
  pat.anchor_age AS age,
  icu.intime AS icu_intime,
  icu.outtime AS icu_outtime
FROM mimiciv_hosp.admissions adm
JOIN mimiciv_hosp.patients pat
  ON adm.subject_id = pat.subject_id
JOIN mimiciv_icu.icustays icu
  ON adm.hadm_id = icu.hadm_id
WHERE icu.first_careunit in ( 'Cardiac Vascular Intensive Care Unit (CVICU)','Coronary Care Unit (CCU)')
  AND EXISTS (
    SELECT 1 
    FROM mimiciv_hosp.diagnoses_icd dx 
    WHERE dx.hadm_id = adm.hadm_id
      AND (dx.icd_code LIKE 'I50%' OR dx.icd_code LIKE '428%')
);

-- 为临时表创建索引
CREATE INDEX idx_icu_hf_cohort_hadm ON icu_hf_cohort (hadm_id);
CREATE INDEX idx_icu_hf_cohort_subject ON icu_hf_cohort (subject_id);

-- 步骤2: 排除标准
DROP TABLE IF EXISTS valid_cohort;
CREATE  TABLE valid_cohort AS
SELECT 
  c.hadm_id,
	c.stay_id,
  c.subject_id,
  c.admittime,
  c.dischtime,
  c.icu_intime,
  c.icu_outtime,
  c.gender,
  c.age
FROM icu_hf_cohort c
WHERE NOT EXISTS (
  SELECT 1
  FROM mimiciv_hosp.diagnoses_icd dx
  WHERE dx.hadm_id = c.hadm_id
    AND (dx.icd_code IN ('N18.6', 'Z99.2') OR dx.icd_code LIKE 'V56%')
)
AND NOT EXISTS (
  -- 排除入ICU前肌酐升高1.5倍
  SELECT 1
  FROM mimiciv_hosp.labevents l1
  JOIN mimiciv_hosp.labevents l2 
      ON l1.subject_id = l2.subject_id
      AND l1.hadm_id = l2.hadm_id
  WHERE l1.hadm_id = c.hadm_id
      AND l1.itemid = 50912
      AND l2.itemid = 50912
      AND l1.valuenum > 0
      AND l2.valuenum > 0
      AND l1.charttime < l2.charttime
      AND l2.charttime < c.icu_intime
      AND (l2.valuenum >= 1.5 * l1.valuenum or l2.valuenum>4.0)
)
AND NOT EXISTS (
    -- 排除条件1: 入院eGFR<15
    SELECT 1
    FROM mimiciv_hosp.labevents l 
    WHERE l.hadm_id = c.hadm_id
        AND l.itemid IN (50920, 53161)
        AND l.valuenum < 15
        AND l.charttime <c.icu_intime
) 
AND NOT EXISTS (
  -- 排除肾脏替代治疗
  SELECT 1
  FROM mimiciv_hosp.procedures_icd proc
  WHERE proc.hadm_id = c.hadm_id
    AND proc.icd_code IN ('5A1D00Z', '5A1D60Z', '3E1M39Z')
)
AND NOT EXISTS (
  -- 排除恶性肿瘤、妊娠等
  SELECT 1
  FROM mimiciv_hosp.diagnoses_icd dx
  WHERE dx.hadm_id = c.hadm_id
    AND (dx.icd_code LIKE 'C%' OR dx.icd_code LIKE 'D0%' 
        OR dx.icd_code LIKE 'O%' OR dx.icd_code IN ('Z33.1', 'Z34%'))
);

-- 为临时表创建索引
CREATE INDEX idx_valid_cohort_hadm ON valid_cohort (hadm_id);
CREATE INDEX idx_valid_cohort_subject ON valid_cohort (subject_id);

-- 步骤3: 生成预测时间点
DROP TABLE IF EXISTS prediction_points;
CREATE  TABLE prediction_points AS
SELECT
  v.hadm_id,
  v.icu_intime + (n * INTERVAL '1 hours') AS prediction_time
FROM valid_cohort v
CROSS JOIN generate_series(1, 72) AS n
WHERE v.icu_intime + (n * INTERVAL '1 hours') < LEAST(v.icu_outtime, v.dischtime);

-- 为临时表创建索引
CREATE INDEX idx_prediction_points_hadm_time ON prediction_points (hadm_id, prediction_time);


-- 步骤8: 构建特征矩阵
DROP TABLE IF EXISTS feature_matrix;
CREATE TABLE feature_matrix AS
SELECT
  pp.hadm_id,
	v.admittime,
	v.icu_intime,
  pp.prediction_time,
  	v.icu_outtime,
v.dischtime,
  -- 人口统计学特征（不变）
  v.Age,
  
  -- 生命体征
  (SELECT heart_rate FROM vital_data vt
   WHERE vt.hadm_id = pp.hadm_id 
     AND vt.charttime <= pp.prediction_time
		 and vt.heart_rate is not null
   ORDER BY vt.charttime DESC
   LIMIT 1) AS Heart_rate,
  
  (SELECT respiratory_rate FROM vital_data vt
   WHERE vt.hadm_id = pp.hadm_id 
     AND vt.charttime <= pp.prediction_time
		 		 and vt.respiratory_rate is not null
   ORDER BY vt.charttime DESC
   LIMIT 1) AS Respiratory_rate,
  
  (SELECT temperature FROM vital_data vt
   WHERE vt.hadm_id = pp.hadm_id 
     AND vt.charttime <= pp.prediction_time
		 		 		 and vt.temperature is not null
   ORDER BY vt.charttime DESC
   LIMIT 1) AS Temperature,
  
  (SELECT sbp FROM vital_data vt
   WHERE vt.hadm_id = pp.hadm_id 
     AND vt.charttime <= pp.prediction_time
		and vt.sbp is not null
   ORDER BY vt.charttime DESC
   LIMIT 1) AS Systolic_blood_pressure,
  
  (SELECT dbp FROM vital_data vt
   WHERE vt.hadm_id = pp.hadm_id 
     AND vt.charttime <= pp.prediction_time
		and vt.dbp is not null
   ORDER BY vt.charttime DESC
   LIMIT 1) AS Diastolic_blood_pressure,
 ---尿量 
  (SELECT urineoutput FROM urine_output_data vt
   WHERE vt.hadm_id=pp.hadm_id
     AND vt.charttime <= pp.prediction_time
		and vt.urineoutput is not null
   ORDER BY vt.charttime DESC
   LIMIT 1) AS urine_output,
  -- 实验室指标


  (SELECT creatinine FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
		  		and l.creatinine is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Scr,
  
  
	
	
  (SELECT bun FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
		  		and l.bun is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Urea_nitrogen,
  
  (SELECT wbc FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
  and l.wbc is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS WBC,
  
  -- 为节省篇幅，其他实验室指标使用相同模式...
  -- 血红蛋白、血小板、PT、INR、pH、PaO2、PaCO2、乳酸、碳酸氢盐、钾、钠、钙、镁、磷酸盐、葡萄糖
    (SELECT hemoglobin FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
  and l.hemoglobin is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Hemoglobin,
	    
		(SELECT platelet FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
  and l.platelet is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Platelet,
	
		(SELECT pt FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
   and l.pt is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS PT,
	 
	 	(SELECT inr FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
		     and l.inr is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS INR,
	 
	 	 	(SELECT ph FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
		 		     and l.ph is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS PH,
	 
	 	 (SELECT pao2 FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
    and l.pao2 is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS PaO2,
	 
	 	 	 (SELECT paco2 FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
    and l.paco2 is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS PaCO2,
	 
	 (SELECT lactate FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
    and l.lactate is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Lactate,
	
		 	(SELECT bicarbonate FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
    and l.bicarbonate is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Bicarbonate,

		 	(SELECT potassium FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
    and l.potassium is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Potassium,

		 	(SELECT sodium FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
     and l.sodium is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Sodium,
			
		 	(SELECT calcium FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
     and l.calcium is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Calcium,
	 
	 		 	(SELECT magnesium FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
     and l.magnesium is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Magnesium,

	 		 	(SELECT phosphate FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
     and l.phosphate is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Phosphate,	 
 
 	 		 	(SELECT glucose FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
	      and l.glucose is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Glucose,	 
	 
  -- 淋巴细胞 (最新值)
  (SELECT lymphocyte FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND charttime <= pp.prediction_time
     AND lymphocyte IS NOT NULL
   ORDER BY charttime DESC 
   LIMIT 1) AS Lymphocyte,
	 
	---白蛋白
	(SELECT albumin FROM lab_data l
	   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
		  		and l.albumin is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Albumin,
		 		 -- 肌钙蛋白
  (SELECT case when troponint is null then 0.001 when troponint>2 then 2 else troponint end FROM lab_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND charttime <= pp.prediction_time
     AND troponint IS NOT NULL
   ORDER BY charttime DESC 
   LIMIT 1) AS troponinT,
	 
	 ---后面的几个缺失值太高，舍弃
-- 	 	   -- D-二聚体
-- 
--  (SELECT d_dimer FROM lab_data l
--    WHERE l.hadm_id = pp.hadm_id 
--      AND l.charttime <= pp.prediction_time
-- 		  		and l.d_dimer is not null
--    ORDER BY l.charttime DESC
--    LIMIT 1) AS d_dimer,
-- 	 ---C反应蛋白	 
-- 	  (SELECT  case when crp is null then 1 when crp>150 then 150 else crp end FROM lab_data l
--    WHERE l.hadm_id = pp.hadm_id 
--      AND l.charttime <= pp.prediction_time
-- 		  		and l.crp is not null
--    ORDER BY l.charttime DESC
--    LIMIT 1) AS crp,
-- 	 --尿蛋白		 
-- 	 	   (SELECT  case when Protein_Creatinine_Ratio is null then 0 else Protein_Creatinine_Ratio end FROM lab_data l
--    WHERE l.hadm_id = pp.hadm_id 
--      AND charttime <= pp.prediction_time
--      AND Protein_Creatinine_Ratio IS NOT NULL
--    ORDER BY charttime DESC 
--    LIMIT 1) AS Protein_Creatinine_Ratio,
-- 	 ---BNP
--   	   (SELECT  case when bnp is null then 100 when bnp>5000 then 5000 else bnp end FROM lab_data l
--    WHERE l.hadm_id = pp.hadm_id 
--      AND charttime <= pp.prediction_time
--      AND bnp IS NOT NULL
--    ORDER BY charttime DESC 
--    LIMIT 1) AS bnp,
-- 	---胱抑素 
--     	   (SELECT cystatin_c FROM lab_data l
--    WHERE l.hadm_id = pp.hadm_id 
--      AND charttime <= pp.prediction_time
--      AND cystatin_c IS NOT NULL
--    ORDER BY charttime DESC 
--    LIMIT 1) AS cystatin_c,
	 
-- 自己计算eGFR	 
	 (SELECT     CASE 
      WHEN l.creatinine > 0 AND v.age IS NOT NULL 
      THEN 
        CASE 
          WHEN v.gender = 'F' THEN 
            145 * (1 - POWER(0.993, v.age)) * EXP(-0.328 * LN(l.creatinine/0.7 + 0.001))
          ELSE 
            145 * (1 - POWER(0.993, v.age)) * EXP(-0.411 * LN(l.creatinine/0.9 + 0.001))
        END 
      ELSE NULL 
    END from lab_data l WHERE l.hadm_id = pp.hadm_id   AND l.charttime <= pp.prediction_time  and l.creatinine is not null ORDER BY l.charttime DESC
   LIMIT 1) AS eGFR,
	 
-- -- Scr最新变化率 (μmol/L/) - 绝对变化率
-- (
--     SELECT 
--         -- 计算变化率: (最新值 - 前次值) / 前次值 * 100
--         100 * (curr_scr.creatinine - prev_scr.creatinine) / NULLIF(prev_scr.creatinine, 0)
--     FROM (
--         -- 获取当前最新肌酐值
--         SELECT creatinine, charttime
--         FROM lab_data 
--         WHERE hadm_id = pp.hadm_id 
--           AND charttime <= pp.prediction_time
--           AND creatinine IS NOT NULL
--         ORDER BY charttime DESC
--         LIMIT 1
--     ) AS curr_scr
--     LEFT JOIN LATERAL (
--         -- 获取前次肌酐值 (排除最新记录)
--         SELECT creatinine
--         FROM lab_data 
--         WHERE hadm_id = pp.hadm_id 
--           AND charttime < curr_scr.charttime  -- 确保是前次记录
--           AND charttime <= pp.prediction_time
--           AND creatinine IS NOT NULL
--         ORDER BY charttime DESC
--         LIMIT 1
--     ) AS prev_scr ON true
-- ) AS Scr_recent_change_rate,
 
	 
		-- sofa 评分
	 	 		 	(SELECT sofa_24hours FROM sofa_data l
   WHERE l.hadm_id = pp.hadm_id 
     AND l.charttime <= pp.prediction_time
	      and l.sofa_24hours is not null
   ORDER BY l.charttime DESC
   LIMIT 1) AS Sofa_score, 
	   v.Gender,--性别
 
  -- 用药情况
  -- 用药情况
-- 	  CASE WHEN EXISTS (
--     SELECT 1 
--     FROM med_data m
--     WHERE m.hadm_id = pp.hadm_id 
--       AND m.charttime <= pp.prediction_time
--       AND m.antiplatelets = 1
--   ) THEN 1 ELSE 0 END AS antiplatelets,
-- 
	  CASE WHEN EXISTS (
    SELECT 1 
    FROM med_data m
    WHERE m.hadm_id = pp.hadm_id 
      AND m.charttime <= pp.prediction_time
      AND m.anticoagulants = 1
  ) THEN 1 ELSE 0 END AS anticoagulants,	
	
  CASE WHEN EXISTS (
    SELECT 1 
    FROM med_data m
    WHERE m.hadm_id = pp.hadm_id 
      AND m.charttime <= pp.prediction_time
      AND m.diuretics = 1
  ) THEN 1 ELSE 0 END AS Diuretics,
  
  CASE WHEN EXISTS (
    SELECT 1 
    FROM med_data m
    WHERE m.hadm_id = pp.hadm_id 
      AND m.charttime <= pp.prediction_time
      AND m.beta_blockers = 1
  ) THEN 1 ELSE 0 END AS Beta_blockers,
  
  CASE WHEN EXISTS (
    SELECT 1 
    FROM med_data m
    WHERE m.hadm_id = pp.hadm_id 
      AND m.charttime <= pp.prediction_time
      AND m.ras_inhibitors = 1
  ) THEN 1 ELSE 0 END AS Ras_inhibitors,
  
  CASE WHEN EXISTS (
    SELECT 1 
    FROM med_data m
    WHERE m.hadm_id = pp.hadm_id 
      AND m.charttime <= pp.prediction_time
      AND m.digoxin = 1
  ) THEN 1 ELSE 0 END AS Digoxin,


	-- 接受心脏手术
	  CASE WHEN EXISTS (
    SELECT 1 
    FROM cardiovascular_surgery_patients m
    WHERE m.hadm_id = pp.hadm_id 
      AND m.chartdate <= pp.prediction_time
  ) THEN 1 ELSE 0 END AS Cardiovascular_surgery,
	 
  -- 合并症（从诊断信息中提取，作为二值特征）
CASE WHEN EXISTS (
    SELECT 1 
    FROM mimiciv_hosp.diagnoses_icd dx
    WHERE dx.hadm_id = pp.hadm_id 
      AND (
        -- 捕获所有ICD-10糖尿病类型 (E10-E14)
        (dx.icd_version = 10 AND dx.icd_code ~ '^E1[0-4]') 
        OR 
        -- 捕获所有ICD-9糖尿病 (250.x)
        (dx.icd_version = 9 AND dx.icd_code LIKE '250%')
      )
) THEN 1 ELSE 0 END AS Diabetes,

  CASE WHEN EXISTS (
    SELECT 1 
    FROM mimiciv_hosp.diagnoses_icd dx
    WHERE dx.hadm_id = pp.hadm_id 
      AND dx.icd_code LIKE 'I25%' -- 冠心病
  ) THEN 1 ELSE 0 END AS CHD,
  
CASE WHEN EXISTS (
    SELECT 1 
    FROM mimiciv_hosp.diagnoses_icd dx
    WHERE dx.hadm_id = pp.hadm_id 
      AND (
        -- ICD-10: 所有高血压类型 (I10-I15)
        (dx.icd_version = 10 AND (dx.icd_code  like 'I10%' or dx.icd_code  like 'I15%')) 
        OR 
        -- ICD-9: 完整高血压谱系 (401-405)
        (dx.icd_version = 9 AND (
            dx.icd_code LIKE '401%'  -- 原发性高血压
            OR dx.icd_code LIKE '405%'  -- 继发性高血压
        ))
      )
) THEN 1 ELSE 0 END AS Hypertension,
  
  CASE WHEN EXISTS (
    SELECT 1 
    FROM mimiciv_hosp.diagnoses_icd dx
    WHERE dx.hadm_id = pp.hadm_id 
      AND dx.icd_code LIKE 'I48%' -- 房颤/房扑
  ) THEN 1 ELSE 0 END AS Atrial_fibrillation,
  
CASE WHEN EXISTS (
    SELECT 1 
    FROM mimiciv_hosp.diagnoses_icd dx
    WHERE dx.hadm_id = pp.hadm_id 
      AND (
--           -- ICD-10 明确COPD诊断 (排除不确定的代码)
          (dx.icd_version = 10 AND dx.icd_code IN ('J440','J441','J449'))
--           OR
--           -- ICD-9 明确COPD诊断 (排除支气管炎等可能混淆的代码)
--           (dx.icd_version = 9 AND dx.icd_code IN (
--               '49120','49121','49122', -- 慢性阻塞性肺病伴有急性加重
--               '4918', '4919',          -- 其他慢性阻塞性肺病
--               '4928',                  -- 其他肺气肿
--               '496'                    -- 慢性气道阻塞，不可归类在他处者
--           ))
      )
) THEN 1 ELSE 0 END AS COPD,
  
  -- AKI标记
  aki.aki_onset,
  aki.aki_stage,
  
  -- 时间窗口预测目标
  CASE WHEN aki.aki_onset IS NOT NULL 
        AND (aki.aki_onset - pp.prediction_time) <= INTERVAL '12 hours' 
       THEN 1 ELSE 0 END AS aki_12h,
  CASE WHEN aki.aki_onset IS NOT NULL 
        AND (aki.aki_onset - pp.prediction_time) <= INTERVAL '24 hours' 
       THEN 1 ELSE 0 END AS aki_24h,
  CASE WHEN aki.aki_onset IS NOT NULL 
        AND (aki.aki_onset - pp.prediction_time) <= INTERVAL '36 hours' 
       THEN 1 ELSE 0 END AS aki_36h,
  CASE WHEN aki.aki_onset IS NOT NULL 
        AND (aki.aki_onset - pp.prediction_time) <= INTERVAL '48 hours' 
       THEN 1 ELSE 0 END AS aki_48h,
  CASE WHEN aki.aki_onset IS NOT NULL 
        AND (aki.aki_onset - pp.prediction_time) <= INTERVAL '60 hours' 
       THEN 1 ELSE 0 END AS aki_60h,
  CASE WHEN aki.aki_onset IS NOT NULL 
        AND (aki.aki_onset - pp.prediction_time) <= INTERVAL '72 hours' 
       THEN 1 ELSE 0 END AS aki_72h
FROM prediction_points pp
JOIN valid_cohort v ON pp.hadm_id = v.hadm_id
JOIN aki_events aki ON pp.hadm_id = aki.hadm_id
order by pp.hadm_id,pp.prediction_time;

-- 最终数据集
SELECT * FROM feature_matrix
WHERE (aki_onset > prediction_time OR aki_onset IS NULL);