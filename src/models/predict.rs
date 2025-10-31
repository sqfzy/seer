use eyre::Result;
use linfa::traits::Predict;
use linfa_trees::DecisionTree;
use ndarray::Array2;

pub struct Predictor {
    pub model: DecisionTree<f64, usize>,
}

impl Predictor {
    pub fn new(model: DecisionTree<f64, usize>) -> Self {
        Self { model }
    }

    pub fn predict(&self, features: &Array2<f64>) -> Vec<usize> {
        self.model.predict(features).to_vec()
    }

    pub fn predict_proba(&self, features: &Array2<f64>) -> Result<Vec<f64>> {
        // Decision tree doesn't provide probability in linfa
        // We'll return binary predictions converted to probabilities
        let predictions = self.predict(features);
        Ok(predictions.iter().map(|&p| p as f64).collect())
    }
}

