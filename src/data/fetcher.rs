use eyre::{Result, WrapErr};
use serde::{Deserialize, Serialize};
use chrono::{DateTime, Utc, TimeZone};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Kline {
    pub open_time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub close_time: i64,
    pub quote_volume: f64,
    pub trades: i64,
    pub taker_buy_base: f64,
    pub taker_buy_quote: f64,
}

pub struct BinanceFetcher {
    client: reqwest::blocking::Client,
    base_url: String,
}

impl BinanceFetcher {
    pub fn new() -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .wrap_err("Failed to create HTTP client")?;

        Ok(Self {
            client,
            base_url: "https://api.binance.com".to_string(),
        })
    }

    /// 获取历史K线数据
    /// interval: 1d (日线), 4h, 1h 等
    /// limit: 最多1000条
    pub fn fetch_klines(
        &self,
        symbol: &str,
        interval: &str,
        start_time: Option<i64>,
        end_time: Option<i64>,
        limit: Option<u32>,
    ) -> Result<Vec<Kline>> {
        let url = format!("{}/api/v3/klines", self.base_url);
        
        let mut params = vec![
            ("symbol", symbol.to_string()),
            ("interval", interval.to_string()),
        ];

        if let Some(st) = start_time {
            params.push(("startTime", st.to_string()));
        }
        if let Some(et) = end_time {
            params.push(("endTime", et.to_string()));
        }
        if let Some(l) = limit {
            params.push(("limit", l.to_string()));
        }

        let response = self.client
            .get(&url)
            .query(&params)
            .send()
            .wrap_err("Failed to fetch klines from Binance")?;

        let raw_data: Vec<serde_json::Value> = response
            .json()
            .wrap_err("Failed to parse Binance response")?;

        let klines: Vec<Kline> = raw_data
            .into_iter()
            .map(|v| {
                let arr = v.as_array().unwrap();
                Kline {
                    open_time: arr[0].as_i64().unwrap(),
                    open: arr[1].as_str().unwrap().parse().unwrap(),
                    high: arr[2].as_str().unwrap().parse().unwrap(),
                    low: arr[3].as_str().unwrap().parse().unwrap(),
                    close: arr[4].as_str().unwrap().parse().unwrap(),
                    volume: arr[5].as_str().unwrap().parse().unwrap(),
                    close_time: arr[6].as_i64().unwrap(),
                    quote_volume: arr[7].as_str().unwrap().parse().unwrap(),
                    trades: arr[8].as_i64().unwrap(),
                    taker_buy_base: arr[9].as_str().unwrap().parse().unwrap(),
                    taker_buy_quote: arr[10].as_str().unwrap().parse().unwrap(),
                }
            })
            .collect();

        tracing::info!("Fetched {} klines for {}", klines.len(), symbol);
        Ok(klines)
    }

    /// 批量获取大量历史数据（自动分页）
    pub fn fetch_all_klines(
        &self,
        symbol: &str,
        interval: &str,
        start_date: DateTime<Utc>,
        end_date: DateTime<Utc>,
    ) -> Result<Vec<Kline>> {
        let mut all_klines = Vec::new();
        let mut current_start = start_date.timestamp_millis();
        let end_ts = end_date.timestamp_millis();

        while current_start < end_ts {
            let klines = self.fetch_klines(
                symbol,
                interval,
                Some(current_start),
                Some(end_ts),
                Some(1000),
            )?;

            if klines.is_empty() {
                break;
            }

            current_start = klines.last().unwrap().close_time + 1;
            all_klines.extend(klines);

            // 避免触发API限流
            std::thread::sleep(Duration::from_millis(500));
        }

        tracing::info!("Total fetched {} klines", all_klines.len());
        Ok(all_klines)
    }
}