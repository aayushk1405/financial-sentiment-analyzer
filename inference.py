import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "machineforgetting/financial-sentiment-analyzer"

def load_model():
    """Loads the fine-tuned FinBERT model and tokenizer from Hugging Face."""
    print("Loading model from Hugging Face...")
    # Grab the tokenizer we just uploaded
    tokenizer = AutoTokenizer.from_pretrained("machineforgetting/financial-sentiment-analyzer")
    # Grab the 268MB brain you found!
    model = AutoModelForSequenceClassification.from_pretrained("machineforgetting/financial_model_results")
    return tokenizer, model

def analyze_sentiment(text, tokenizer, model):
    """
    Passes text through the model and returns a probabilistic distribution 
    across Bearish, Neutral, and Bullish categories.
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = F.softmax(outputs.logits, dim=1).squeeze().tolist()

    # This perfectly matches your config.json (0: Bearish, 1: Neutral, 2: Bullish)
    labels = ["Bearish", "Neutral", "Bullish"] 
    
    results = {label: round(prob, 4) for label, prob in zip(labels, probabilities)}
    sorted_results = dict(sorted(results.items(), key=lambda item: item[1], reverse=True))
    
    return sorted_results

if __name__ == "__main__":
    tokenizer, model = load_model()

    test_headlines = [
        "The company reported a 20%  increase in Q3 revenue, exceeding market expectations.",
        "Fed signals a potential interest rate hike next quarter amidst rising inflation concerns.",
        "Markets remain flat as investors await the upcoming tech earnings reports."
    ]

    print("\n--- Running Inference ---")
    for headline in test_headlines:
        print(f"\nHeadline: '{headline}'")
        distribution = analyze_sentiment(headline, tokenizer, model)
        print("Sentiment Distribution:")
        for sentiment, prob in distribution.items():
            print(f"  - {sentiment}: {prob * 100:.2f}%")