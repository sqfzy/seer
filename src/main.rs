use chrono::{Duration, Utc};
use eyre::Result;
use linfa::traits::Predict;
use polars::prelude::*;
use tracing_subscriber;

mod backtest;
mod data;
mod features;
mod labeling;
mod models;

use backtest::engine::BacktestEngine;
use data::fetcher::BinanceFetcher;
use features::engineering::FeatureEngineer;
use labeling::strategy::LabelGenerator;
use models::train::{MetricsReport, ModelTrainer};

fn main() -> Result<()> {
    // 初始化日志和错误处理
    color_eyre::install()?;
    tracing_subscriber::fmt::init();

    tracing::info!("🚀 Starting ETH Entry Predictor");

    // 1. 数据获取
    tracing::info!("📊 Fetching historical data...");
    let fetcher = BinanceFetcher::new()?;

    let end_date = Utc::now();
    let start_date = end_date - Duration::days(730);

    let klines = fetcher.fetch_all_klines("ETHUSDT", "1d", start_date, end_date)?;

    tracing::info!("✅ Fetched {} daily klines", klines.len());

    // 2. 转换为DataFrame
    let df = klines_to_dataframe(klines)?;
    tracing::info!("DataFrame shape: {:?}", df.shape());

    // 3. 特征工程
    tracing::info!("🔧 Creating features...");
    let df_with_features = FeatureEngineer::create_features(&df)?;

    // 4. 生成标签
    tracing::info!("🏷️  Generating labels...");
    let label_gen = LabelGenerator::default();
    let df_labeled = label_gen.generate_labels(&df_with_features)?;

    // 5. 保存处理后的数据
    save_dataframe(&mut df_labeled.clone(), "data/eth_processed.parquet")?;
    tracing::info!("💾 Saved processed data");

    // 6. 模型训练
    tracing::info!("🎯 Training model with cross-validation...");
    let trainer = ModelTrainer::new();
    let dataset = trainer.prepare_dataset(&df_labeled)?;

    // 时间序列交叉验证
    let splits = trainer.time_series_split(&dataset, 3)?;
    let mut all_metrics = Vec::new();

    for (i, (train_set, test_set)) in splits.iter().enumerate() {
        tracing::info!("--- Fold {} ---", i + 1);

        let model = trainer.train_decision_tree(train_set, Some(10), 20)?;
        let metrics = trainer.evaluate_model(&model, test_set)?;

        tracing::info!("{}", metrics);
        all_metrics.push(metrics);
    }

    // 平均性能
    let avg_accuracy =
        all_metrics.iter().map(|m| m.accuracy).sum::<f64>() / all_metrics.len() as f64;
    let avg_precision =
        all_metrics.iter().map(|m| m.precision).sum::<f64>() / all_metrics.len() as f64;
    let avg_recall = all_metrics.iter().map(|m| m.recall).sum::<f64>() / all_metrics.len() as f64;
    let avg_f1 = all_metrics.iter().map(|m| m.f1_score).sum::<f64>() / all_metrics.len() as f64;

    tracing::info!("=== Average Cross-Validation Metrics ===");
    tracing::info!("Accuracy: {:.2}%", avg_accuracy * 100.0);
    tracing::info!("Precision: {:.2}%", avg_precision * 100.0);
    tracing::info!("Recall: {:.2}%", avg_recall * 100.0);
    tracing::info!("F1 Score: {:.2}%", avg_f1 * 100.0);

    // 7. 在全数据集上训练最终模型
    tracing::info!("🎓 Training final model on full dataset...");
    let final_model = trainer.train_decision_tree(&dataset, Some(10), 20)?;

    // 8. 回测
    tracing::info!("📈 Running backtest...");
    let predictions = final_model.predict(&dataset);
    let predictions_vec: Vec<usize> = predictions.to_vec();

    let backtest_engine = BacktestEngine::default();
    let backtest_result = backtest_engine.run_backtest(&df_labeled, &predictions_vec)?;

    tracing::info!("\n{}", backtest_result);

    // 9. 保存最终模型（linfa不直接支持序列化，需要手动实现）
    tracing::info!("✅ Training pipeline completed!");

    Ok(())
}

fn klines_to_dataframe(klines: Vec<data::fetcher::Kline>) -> Result<DataFrame> {
    let open_time: Vec<i64> = klines.iter().map(|k| k.open_time).collect();
    let open: Vec<f64> = klines.iter().map(|k| k.open).collect();
    let high: Vec<f64> = klines.iter().map(|k| k.high).collect();
    let low: Vec<f64> = klines.iter().map(|k| k.low).collect();
    let close: Vec<f64> = klines.iter().map(|k| k.close).collect();
    let volume: Vec<f64> = klines.iter().map(|k| k.volume).collect();

    let df = DataFrame::new(vec![
        Column::new("timestamp".into(), open_time),
        Column::new("open".into(), open),
        Column::new("high".into(), high),
        Column::new("low".into(), low),
        Column::new("close".into(), close),
        Column::new("volume".into(), volume),
    ])?;

    Ok(df)
}

fn save_dataframe(df: &mut DataFrame, path: &str) -> Result<()> {
    use std::fs::File;

    std::fs::create_dir_all("data")?;
    let mut file = File::create(path)?;
    ParquetWriter::new(&mut file).finish(df)?;

    Ok(())
}

