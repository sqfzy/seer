use eyre::Result;
use ndarray::Array1;
use polars::prelude::*;

#[derive(Debug, Clone)]
pub struct Trade {
    pub entry_time: i64,
    pub entry_price: f64,
    pub exit_time: i64,
    pub exit_price: f64,
    pub return_pct: f64,
    pub max_drawdown: f64,
}

#[derive(Debug, Clone)]
pub struct BacktestResult {
    pub trades: Vec<Trade>,
    pub total_return: f64,
    pub win_rate: f64,
    pub avg_win: f64,
    pub avg_loss: f64,
    pub profit_factor: f64,
    pub max_drawdown: f64,
    pub sharpe_ratio: f64,
    pub num_trades: usize,
}

pub struct BacktestEngine {
    pub holding_period: usize,
    pub stop_loss_atr_mult: f64,
    pub take_profit_pct: f64,
}

impl Default for BacktestEngine {
    fn default() -> Self {
        Self {
            holding_period: 21,
            stop_loss_atr_mult: 2.0,
            take_profit_pct: 0.08,
        }
    }
}

impl BacktestEngine {
    pub fn run_backtest(&self, df: &DataFrame, predictions: &[usize]) -> Result<BacktestResult> {
        let close = self.extract_column(df, "close")?;
        let high = self.extract_column(df, "high")?;
        let low = self.extract_column(df, "low")?;
        let atr = self.extract_column(df, "atr_14")?;
        let timestamp = self.extract_i64_column(df, "timestamp")?;

        let mut trades = Vec::new();
        let mut equity_curve = vec![1.0]; // 起始资金为1
        let mut peak = 1.0;
        let mut max_dd = 0.0_f64;

        let mut i = 0;
        while i < predictions.len() {
            // 只在预测为1（好的入场点）时开仓
            if predictions[i] == 1 && i + self.holding_period < close.len() {
                let entry_price = close[i];
                let entry_time = timestamp[i];
                let stop_loss = entry_price - self.stop_loss_atr_mult * atr[i];
                let take_profit = entry_price * (1.0 + self.take_profit_pct);

                let mut exit_price = close[i];
                let mut exit_time = timestamp[i];
                let mut max_drawdown_in_trade = 0.0_f64;

                // 模拟持仓过程
                for j in (i + 1)..=(i + self.holding_period).min(close.len() - 1) {
                    // 检查止损
                    if low[j] <= stop_loss {
                        exit_price = stop_loss;
                        exit_time = timestamp[j];
                        break;
                    }

                    // 检查止盈
                    if high[j] >= take_profit {
                        exit_price = take_profit;
                        exit_time = timestamp[j];
                        break;
                    }

                    // 记录最大回撤
                    let current_drawdown = (low[j] - entry_price) / entry_price;
                    max_drawdown_in_trade = max_drawdown_in_trade.min(current_drawdown);

                    // 如果到达持仓期限，按收盘价退出
                    if j == (i + self.holding_period).min(close.len() - 1) {
                        exit_price = close[j];
                        exit_time = timestamp[j];
                    }
                }

                let return_pct = (exit_price - entry_price) / entry_price;

                trades.push(Trade {
                    entry_time,
                    entry_price,
                    exit_time,
                    exit_price,
                    return_pct,
                    max_drawdown: max_drawdown_in_trade,
                });

                // 更新权益曲线
                let current_equity = equity_curve.last().unwrap() * (1.0 + return_pct);
                equity_curve.push(current_equity);

                // 更新最大回撤
                if current_equity > peak {
                    peak = current_equity;
                }
                let drawdown = (peak - current_equity) / peak;
                max_dd = max_dd.max(drawdown);

                // 跳过持仓期间
                i += self.holding_period;
            } else {
                i += 1;
            }
        }

        // 计算统计指标
        let num_trades = trades.len();
        let wins: Vec<&Trade> = trades.iter().filter(|t| t.return_pct > 0.0).collect();
        let losses: Vec<&Trade> = trades.iter().filter(|t| t.return_pct <= 0.0).collect();

        let total_return = if num_trades > 0 {
            equity_curve.last().unwrap() - 1.0
        } else {
            0.0
        };

        let win_rate = if num_trades > 0 {
            wins.len() as f64 / num_trades as f64
        } else {
            0.0
        };

        let avg_win = if !wins.is_empty() {
            wins.iter().map(|t| t.return_pct).sum::<f64>() / wins.len() as f64
        } else {
            0.0
        };

        let avg_loss = if !losses.is_empty() {
            losses.iter().map(|t| t.return_pct).sum::<f64>() / losses.len() as f64
        } else {
            0.0
        };

        let profit_factor = if avg_loss != 0.0 {
            (avg_win * wins.len() as f64) / (avg_loss.abs() * losses.len() as f64)
        } else {
            f64::INFINITY
        };

        // 计算夏普比率（简化版，假设无风险利率=0）
        let returns: Vec<f64> = trades.iter().map(|t| t.return_pct).collect();
        let sharpe_ratio = if !returns.is_empty() {
            let mean_return = returns.iter().sum::<f64>() / returns.len() as f64;
            let std_dev = (returns
                .iter()
                .map(|r| (r - mean_return).powi(2))
                .sum::<f64>()
                / returns.len() as f64)
                .sqrt();

            if std_dev != 0.0 {
                mean_return / std_dev * (252.0_f64 / self.holding_period as f64).sqrt()
            } else {
                0.0
            }
        } else {
            0.0
        };

        Ok(BacktestResult {
            trades,
            total_return,
            win_rate,
            avg_win,
            avg_loss,
            profit_factor,
            max_drawdown: max_dd,
            sharpe_ratio,
            num_trades,
        })
    }

    fn extract_column(&self, df: &DataFrame, name: &str) -> Result<Vec<f64>> {
        let series = df.column(name)?;
        Ok(series
            .f64()?
            .into_iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect())
    }

    fn extract_i64_column(&self, df: &DataFrame, name: &str) -> Result<Vec<i64>> {
        let series = df.column(name)?;
        Ok(series.i64()?.into_iter().map(|v| v.unwrap_or(0)).collect())
    }
}

impl std::fmt::Display for BacktestResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "=== Backtest Results ===\n\
             Total Trades: {}\n\
             Total Return: {:.2}%\n\
             Win Rate: {:.2}%\n\
             Avg Win: {:.2}%\n\
             Avg Loss: {:.2}%\n\
             Profit Factor: {:.2}\n\
             Max Drawdown: {:.2}%\n\
             Sharpe Ratio: {:.2}",
            self.num_trades,
            self.total_return * 100.0,
            self.win_rate * 100.0,
            self.avg_win * 100.0,
            self.avg_loss * 100.0,
            self.profit_factor,
            self.max_drawdown * 100.0,
            self.sharpe_ratio
        )
    }
}

