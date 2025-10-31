use eyre::Result;
use polars::prelude::*;
use ndarray::Array1;
use crate::features::indicators::*;

pub struct FeatureEngineer;

impl FeatureEngineer {
    pub fn create_features(df: &DataFrame) -> Result<DataFrame> {
        let close = Self::extract_column(df, "close")?;
        let high = Self::extract_column(df, "high")?;
        let low = Self::extract_column(df, "low")?;
        let volume = Self::extract_column(df, "volume")?;

        let mut new_df = df.clone();

        // 趋势指标
        Self::add_column(&mut new_df, "ema_7", ema(&close.view(), 7)?)?;
        Self::add_column(&mut new_df, "ema_25", ema(&close.view(), 25)?)?;
        Self::add_column(&mut new_df, "ema_99", ema(&close.view(), 99)?)?;
        Self::add_column(&mut new_df, "sma_200", sma(&close.view(), 200)?)?;

        // MACD
        let macd_result = macd(&close.view(), 12, 26, 9)?;
        Self::add_column(&mut new_df, "macd", macd_result.macd_line)?;
        Self::add_column(&mut new_df, "macd_signal", macd_result.signal_line)?;
        Self::add_column(&mut new_df, "macd_hist", macd_result.histogram)?;

        // 动量指标
        Self::add_column(&mut new_df, "rsi_14", rsi(&close.view(), 14)?)?;
        Self::add_column(&mut new_df, "roc_10", roc(&close.view(), 10)?)?;
        Self::add_column(&mut new_df, "roc_20", roc(&close.view(), 20)?)?;

        // 波动率指标
        let atr_14 = atr(&high.view(), &low.view(), &close.view(), 14)?;
        Self::add_column(&mut new_df, "atr_14", atr_14.clone())?;

        // 布林带
        let bb = bollinger_bands(&close.view(), 20, 2.0)?;
        Self::add_column(&mut new_df, "bb_upper", bb.upper.clone())?;
        Self::add_column(&mut new_df, "bb_middle", bb.middle.clone())?;
        Self::add_column(&mut new_df, "bb_lower", bb.lower.clone())?;

        // 价格相对位置
        let bb_position = (&close - &bb.lower) / (&bb.upper - &bb.lower);
        Self::add_column(&mut new_df, "bb_position", bb_position)?;

        // 成交量指标
        Self::add_column(&mut new_df, "volume_sma_20", sma(&volume.view(), 20)?)?;
        let volume_ratio = &volume / &sma(&volume.view(), 20)?;
        Self::add_column(&mut new_df, "volume_ratio", volume_ratio)?;

        // 价格变化
        let returns = Self::compute_returns(&close)?;
        Self::add_column(&mut new_df, "returns", returns.clone())?;

        // 波动率（标准差）
        let volatility = Self::rolling_std(&returns, 20)?;
        Self::add_column(&mut new_df, "volatility_20", volatility)?;

        // 高低点距离
        let hl_ratio = (&high - &low) / &close;
        Self::add_column(&mut new_df, "hl_ratio", hl_ratio)?;

        // ATR 归一化
        let atr_pct = &atr_14 / &close * 100.0;
        Self::add_column(&mut new_df, "atr_pct", atr_pct)?;

        tracing::info!("Created {} features", new_df.width() - df.width());
        Ok(new_df)
    }

    fn extract_column(df: &DataFrame, name: &str) -> Result<Array1<f64>> {
        let series = df.column(name)?;
        let values: Vec<f64> = series
            .f64()?
            .into_iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        Ok(Array1::from_vec(values))
    }

    fn add_column(df: &mut DataFrame, name: &str, data: Array1<f64>) -> Result<()> {
        let series = Series::new(name.into(), data.to_vec());
        df.with_column(series)?;
        Ok(())
    }

    fn compute_returns(prices: &Array1<f64>) -> Result<Array1<f64>> {
        let len = prices.len();
        let mut returns = Array1::from_elem(len, f64::NAN);
        
        for i in 1..len {
            if prices[i - 1] != 0.0 {
                returns[i] = (prices[i] - prices[i - 1]) / prices[i - 1];
            }
        }
        
        Ok(returns)
    }

    fn rolling_std(data: &Array1<f64>, window: usize) -> Result<Array1<f64>> {
        let len = data.len();
        let mut result = Array1::from_elem(len, f64::NAN);

        for i in window..len {
            let slice = data.slice(ndarray::s![i - window..i]);
            result[i] = slice.std(0.0);
        }

        Ok(result)
    }
}
