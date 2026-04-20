 # Financial News Sentiment Analyzer

An NLP classification engine fine-tuned to extract actionable market sentiment from financial news and text. 

I used a pre-trained FinBERT model,modified the last layer of its neural network to output a softmax probabalistic distribution such that it gives 1 of these 3 categories: **Bullish**, **Neutral**, and **Bearish**.

Model weights and the custom tokenizer are hosted and available for direct inference on Hugging Face: [machineforgetting/financial-sentiment-analyzer](https://huggingface.co/machineforgetting/financial-sentiment-analyzer)

## Web Interface (Gradio)
To make the model immediately accessible, I engineered and deployed an interactive Gradio web application hosted on Hugging Face Spaces. Users can input raw financial headlines into the UI and instantly visualize the model's computed probabilistic distribution across all three market sentiments.

## Performance Metrics
To ensure robustness against noisy, real-world data and to avoid overfitting,the model was evaluated using out-of-distribution (OOD) testing on the Twitter Financial News dataset, achieving the following metrics:
* **Accuracy:** 70.77%
* **F1 Score:** 70.45%

## Repository Structure
* `MarketSentiment.ipynb`: The core training notebook containing the data pipeline, model modification (custom 3-category classification head), PyTorch training loop, and OOD evaluation.
* `inference.py`: A lightweight, self-contained script demonstrating how to pull the deployed model from Hugging Face and generate probabilistic sentiment distributions for new text.
* `requirements.txt`: Python dependencies.

## Quick Start (Usage)
You can run this model directly using the Hugging Face `pipeline` for sequence classification:

```python
from transformers import pipeline

# Initialize the pipeline with the deployed model
analyzer = pipeline("text-classification", model="machineforgetting/financial-sentiment-analyzer")

text = "The company reported a 20% increase in Q3 revenue, exceeding market expectations."
result = analyzer(text)

print(result) 
# Example Output: [{'label': 'Bullish', 'score': 0.89}]
