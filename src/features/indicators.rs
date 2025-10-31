use eyre::Result;
use ndarray::{Array1, ArrayView1};

/// 简单移动平均
pub fn sma(data: &ArrayView1<f64>, period: usize) -> Result<Array1<f64>> {
    let len = data.len();
    let mut result = Array1::from_elem(len, f64::NAN);

    if len < period {
        return Ok(result);
    }

    for i in (period - 1)..len {
        let sum: f64 = data.slice(ndarray::s![i + 1 - period..=i]).sum();
        result[i] = sum / period as f64;
    }

    Ok(result)
}

/// 指数移动平均
pub fn ema(data: &ArrayView1<f64>, period: usize) -> Result<Array1<f64>> {
    let len = data.len();
    let mut result = Array1::from_elem(len, f64::NAN);

    if len < period {
        return Ok(result);
    }

    let alpha = 2.0 / (period as f64 + 1.0);

    // 第一个值用SMA
    let first_sma: f64 = data.slice(ndarray::s![..period]).sum() / period as f64;
    result[period - 1] = first_sma;

    for i in period..len {
        result[i] = alpha * data[i] + (1.0 - alpha) * result[i - 1];
    }

    Ok(result)
}

/// RSI (相对强弱指数)
pub fn rsi(data: &ArrayView1<f64>, period: usize) -> Result<Array1<f64>> {
    let len = data.len();
    let mut result = Array1::from_elem(len, f64::NAN);

    if len < period + 1 {
        return Ok(result);
    }

    let mut gains = Vec::new();
    let mut losses = Vec::new();

    for i in 1..len {
        let change = data[i] - data[i - 1];
        if change > 0.0 {
            gains.push(change);
            losses.push(0.0);
        } else {
            gains.push(0.0);
            losses.push(-change);
        }
    }

    let gains_arr = Array1::from_vec(gains);
    let losses_arr = Array1::from_vec(losses);

    let avg_gain = ema(&gains_arr.view(), period)?;
    let avg_loss = ema(&losses_arr.view(), period)?;

    for i in period..avg_gain.len() {
        if avg_loss[i] == 0.0 {
            result[i + 1] = 100.0;
        } else {
            let rs = avg_gain[i] / avg_loss[i];
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs));
        }
    }

    Ok(result)
}

/// ATR (真实波幅)
pub fn atr(
    high: &ArrayView1<f64>,
    low: &ArrayView1<f64>,
    close: &ArrayView1<f64>,
    period: usize,
) -> Result<Array1<f64>> {
    let len = high.len();
    let mut tr = Array1::from_elem(len, f64::NAN);

    for i in 1..len {
        let hl = high[i] - low[i];
        let hc = (high[i] - close[i - 1]).abs();
        let lc = (low[i] - close[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
    }

    ema(&tr.view(), period)
}

/// MACD
pub struct MacdResult {
    pub macd_line: Array1<f64>,
    pub signal_line: Array1<f64>,
    pub histogram: Array1<f64>,
}

pub fn macd(
    data: &ArrayView1<f64>,
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
) -> Result<MacdResult> {
    let ema_fast = ema(data, fast_period)?;
    let ema_slow = ema(data, slow_period)?;

    let macd_line = &ema_fast - &ema_slow;
    let signal_line = ema(&macd_line.view(), signal_period)?;
    let histogram = &macd_line - &signal_line;

    Ok(MacdResult {
        macd_line,
        signal_line,
        histogram,
    })
}

/// 布林带
pub struct BollingerBands {
    pub upper: Array1<f64>,
    pub middle: Array1<f64>,
    pub lower: Array1<f64>,
}

pub fn bollinger_bands(
    data: &ArrayView1<f64>,
    period: usize,
    num_std: f64,
) -> Result<BollingerBands> {
    let middle = sma(data, period)?;
    let len = data.len();
    let mut upper = Array1::from_elem(len, f64::NAN);
    let mut lower = Array1::from_elem(len, f64::NAN);

    for i in (period - 1)..len {
        let slice = data.slice(ndarray::s![i + 1 - period..=i]);
        let std_dev = slice.std(0.0);
        upper[i] = middle[i] + num_std * std_dev;
        lower[i] = middle[i] - num_std * std_dev;
    }

    Ok(BollingerBands {
        upper,
        middle,
        lower,
    })
}

/// ROC (变化率)
pub fn roc(data: &ArrayView1<f64>, period: usize) -> Result<Array1<f64>> {
    let len = data.len();
    let mut result = Array1::from_elem(len, f64::NAN);

    for i in period..len {
        if data[i - period] != 0.0 {
            result[i] = ((data[i] - data[i - period]) / data[i - period]) * 100.0;
        }
    }

    Ok(result)
}

