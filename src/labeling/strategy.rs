use eyre::Result;
use ndarray::Array1;
use polars::prelude::*;

/// 标签生成器：定义什么是"好的入场点"
///
/// 策略：未来N天内，能达到目标收益率，且最大回撤小于阈值
pub struct LabelGenerator {
    pub forward_days: usize,      // 持仓天数 (例如: 14-21天)
    pub target_return: f64,       // 目标收益率 (例如: 8%)
    pub max_drawdown_pct: f64,    // 最大允许回撤 (例如: 5%)
    pub atr_stop_multiplier: f64, // ATR止损倍数 (例如: 2.0)
}

impl Default for LabelGenerator {
    fn default() -> Self {
        Self {
            forward_days: 21,         // 3周
            target_return: 0.08,      // 8%收益
            max_drawdown_pct: 0.05,   // 5%最大回撤
            atr_stop_multiplier: 2.0, // 2倍ATR止损
        }
    }
}

impl LabelGenerator {
    pub fn generate_labels(&self, df: &DataFrame) -> Result<DataFrame> {
        let close = self.extract_f64_column(df, "close")?;
        let high = self.extract_f64_column(df, "high")?;
        let low = self.extract_f64_column(df, "low")?;
        let atr = self.extract_f64_column(df, "atr_14")?;

        let len = close.len();
        let mut labels = Vec::with_capacity(len);
        let mut forward_returns = Vec::with_capacity(len);
        let mut max_favorable = Vec::with_capacity(len);
        let mut max_adverse = Vec::with_capacity(len);

        for i in 0..len {
            if i + self.forward_days >= len || close[i].is_nan() || atr[i].is_nan() {
                labels.push(0);
                forward_returns.push(f64::NAN);
                max_favorable.push(f64::NAN);
                max_adverse.push(f64::NAN);
                continue;
            }

            let entry_price = close[i];
            let stop_loss = entry_price - self.atr_stop_multiplier * atr[i];
            let take_profit = entry_price * (1.0 + self.target_return);

            let mut max_gain = 0.0_f64;
            let mut max_loss = 0.0_f64;
            let mut hit_target = false;
            let mut hit_stop = false;

            // 向前看N天
            for j in (i + 1)..=(i + self.forward_days).min(len - 1) {
                let current_high = high[j];
                let current_low = low[j];

                // 检查是否触及止损
                if current_low <= stop_loss {
                    hit_stop = true;
                    break;
                }

                // 检查是否达到目标
                if current_high >= take_profit {
                    hit_target = true;
                    break;
                }

                // 记录最大盈利和亏损
                let gain = (current_high - entry_price) / entry_price;
                let loss = (current_low - entry_price) / entry_price;

                max_gain = max_gain.max(gain);
                max_loss = max_loss.min(loss);
            }

            let final_return =
                (close[(i + self.forward_days).min(len - 1)] - entry_price) / entry_price;

            // 标签生成逻辑：
            // 1 = 好的入场点（达到目标且未触及止损）
            // 0 = 不好的入场点
            let is_good_entry = hit_target && !hit_stop && max_loss > -self.max_drawdown_pct;

            labels.push(if is_good_entry { 1 } else { 0 });
            forward_returns.push(final_return);
            max_favorable.push(max_gain);
            max_adverse.push(max_loss);
        }

        let mut result = df.clone();
        result.with_column(Column::new("label".into(), &labels))?;
        result.with_column(Column::new("forward_return".into(), forward_returns))?;
        result.with_column(Column::new("max_favorable_excursion".into(), max_favorable))?;
        result.with_column(Column::new("max_adverse_excursion".into(), max_adverse))?;

        // 统计标签分布
        let positive_count = labels.iter().filter(|&&x| x == 1).count();
        let total_count = labels.len();
        tracing::info!(
            "Label distribution: {} positive ({:.2}%), {} negative",
            positive_count,
            positive_count as f64 / total_count as f64 * 100.0,
            total_count - positive_count
        );

        Ok(result)
    }

    fn extract_f64_column(&self, df: &DataFrame, name: &str) -> Result<Vec<f64>> {
        let series = df.column(name)?;
        Ok(series
            .f64()?
            .into_iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect())
    }
}

