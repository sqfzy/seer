use eyre::{Result, WrapErr};
use linfa::prelude::*;
use linfa_trees::{DecisionTree, SplitQuality};
use ndarray::{Array1, Array2};
use polars::prelude::*;
use std::collections::HashMap;

pub struct ModelTrainer {
    pub feature_columns: Vec<String>,
    pub label_column: String,
}

impl ModelTrainer {
    pub fn new() -> Self {
        Self {
            feature_columns: vec![
                // 趋势指标
                "ema_7",
                "ema_25",
                "ema_99",
                "sma_200",
                // MACD
                "macd",
                "macd_signal",
                "macd_hist",
                // 动量指标
                "rsi_14",
                "roc_10",
                "roc_20",
                // 波动率指标
                "atr_14",
                "atr_pct",
                "volatility_20",
                // 布林带
                "bb_upper",
                "bb_middle",
                "bb_lower",
                "bb_position",
                // 成交量
                "volume_ratio",
                // 价格特征
                "returns",
                "hl_ratio",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            label_column: "label".to_string(),
        }
    }

    /// 准备训练数据：移除NaN并转换为ndarray格式
    pub fn prepare_dataset(&self, df: &DataFrame) -> Result<Dataset<f64, usize, ndarray::Ix1>> {
        // 过滤掉包含NaN的行
        let mut df_clean = df.clone();

        // 选择特征列和标签列
        let mut select_cols = self.feature_columns.clone();
        select_cols.push(self.label_column.clone());

        df_clean = df_clean.select(&select_cols)?;

        // 删除包含null的行
        df_clean = df_clean.drop_nulls::<String>(None)?;

        tracing::info!("Clean dataset size: {} rows", df_clean.height());

        // 提取特征矩阵
        let n_rows = df_clean.height();
        let n_features = self.feature_columns.len();
        let mut features = Array2::<f64>::zeros((n_rows, n_features));

        for (j, col_name) in self.feature_columns.iter().enumerate() {
            let series = df_clean.column(col_name)?;
            let values: Vec<f64> = series
                .f64()?
                .into_iter()
                .map(|v| v.unwrap_or(0.0))
                .collect();

            for (i, &val) in values.iter().enumerate() {
                features[[i, j]] = val;
            }
        }

        // 提取标签
        let label_series = df_clean.column(&self.label_column)?;
        let labels: Vec<usize> = label_series
            .i32()?
            .into_iter()
            .map(|v| v.unwrap_or(0) as usize)
            .collect();
        let targets = Array1::from_vec(labels);

        // 创建 linfa Dataset
        let dataset =
            Dataset::new(features, targets).with_feature_names(self.feature_columns.clone());

        tracing::info!(
            "Dataset prepared: {} samples, {} features",
            dataset.nsamples(),
            dataset.nfeatures()
        );

        Ok(dataset)
    }

    /// 时间序列交叉验证分割
    pub fn time_series_split(
        &self,
        dataset: &Dataset<f64, usize, ndarray::Ix1>,
        n_splits: usize,
    ) -> Result<
        Vec<(
            Dataset<f64, usize, ndarray::Ix1>,
            Dataset<f64, usize, ndarray::Ix1>,
        )>,
    > {
        let total_samples = dataset.nsamples();
        let test_size = total_samples / (n_splits + 1);
        let mut splits = Vec::new();

        for i in 1..=n_splits {
            let train_end = test_size * i;
            let test_end = (test_size * (i + 1)).min(total_samples);

            if train_end >= total_samples || test_end > total_samples {
                break;
            }

            // 手动分割数据
            let train_records = dataset
                .records()
                .slice(ndarray::s![..train_end, ..])
                .to_owned();
            let train_targets = dataset.targets().slice(ndarray::s![..train_end]).to_owned();

            let test_records = dataset
                .records()
                .slice(ndarray::s![train_end..test_end, ..])
                .to_owned();
            let test_targets = dataset
                .targets()
                .slice(ndarray::s![train_end..test_end])
                .to_owned();

            let train_set = Dataset::new(train_records, train_targets);
            let test_set = Dataset::new(test_records, test_targets);

            tracing::info!(
                "Split {}: train={}, test={}",
                i,
                train_set.nsamples(),
                test_set.nsamples()
            );

            splits.push((train_set, test_set));
        }

        Ok(splits)
    }

    /// 训练决策树模型
    pub fn train_decision_tree(
        &self,
        train_data: &Dataset<f64, usize, ndarray::Ix1>,
        max_depth: Option<usize>,
        min_samples_split: usize,
    ) -> Result<DecisionTree<f64, usize>> {
        tracing::info!("Training Decision Tree...");

        let model = DecisionTree::params()
            .split_quality(SplitQuality::Gini)
            .max_depth(max_depth)
            .min_weight_split(min_samples_split as f32)
            .fit(train_data)
            .wrap_err("Failed to train decision tree")?;

        Ok(model)
    }

    /// 评估模型性能
    pub fn evaluate_model(
        &self,
        model: &DecisionTree<f64, usize>,
        test_data: &Dataset<f64, usize, ndarray::Ix1>,
    ) -> Result<MetricsReport> {
        let predictions = model.predict(test_data);
        let actual = test_data.targets();

        let mut tp = 0; // True Positives
        let mut fp = 0; // False Positives
        let mut tn = 0; // True Negatives
        let mut fn_count = 0; // False Negatives

        for i in 0..predictions.len() {
            match (actual[i], predictions[i]) {
                (1, 1) => tp += 1,
                (0, 1) => fp += 1,
                (0, 0) => tn += 1,
                (1, 0) => fn_count += 1,
                _ => {}
            }
        }

        let accuracy = (tp + tn) as f64 / predictions.len() as f64;
        let precision = if tp + fp > 0 {
            tp as f64 / (tp + fp) as f64
        } else {
            0.0
        };
        let recall = if tp + fn_count > 0 {
            tp as f64 / (tp + fn_count) as f64
        } else {
            0.0
        };
        let f1_score = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };

        Ok(MetricsReport {
            accuracy,
            precision,
            recall,
            f1_score,
            true_positives: tp,
            false_positives: fp,
            true_negatives: tn,
            false_negatives: fn_count,
        })
    }

    /// 获取特征重要性（基于决策树）
    pub fn feature_importance(&self, model: &DecisionTree<f64, usize>) -> HashMap<String, f64> {
        // 注意：linfa的DecisionTree可能不直接提供feature_importance
        // 这里我们返回一个占位实现
        // 实际使用时可以通过训练多个模型统计特征使用频率

        let mut importance = HashMap::new();
        for feature in &self.feature_columns {
            importance.insert(feature.clone(), 1.0 / self.feature_columns.len() as f64);
        }
        importance
    }
}

#[derive(Debug, Clone)]
pub struct MetricsReport {
    pub accuracy: f64,
    pub precision: f64,
    pub recall: f64,
    pub f1_score: f64,
    pub true_positives: usize,
    pub false_positives: usize,
    pub true_negatives: usize,
    pub false_negatives: usize,
}

impl std::fmt::Display for MetricsReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Accuracy: {:.2}% | Precision: {:.2}% | Recall: {:.2}% | F1: {:.2}%\n\
             TP: {} | FP: {} | TN: {} | FN: {}",
            self.accuracy * 100.0,
            self.precision * 100.0,
            self.recall * 100.0,
            self.f1_score * 100.0,
            self.true_positives,
            self.false_positives,
            self.true_negatives,
            self.false_negatives
        )
    }
}

