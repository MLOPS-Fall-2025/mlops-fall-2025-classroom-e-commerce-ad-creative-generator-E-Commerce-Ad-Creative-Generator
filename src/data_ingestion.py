import pandas as pd
import os

def load_data(output_path="data/products.csv"):
    # Mock data representing e-commerce products
    data = {
        "product_name": ["Wireless Headphones", "Organic Coffee Beans", "Running Shoes"],
        "category": ["Electronics", "Food", "Fashion"],
        "description": [
            "Noise cancelling, 20h battery life, deep bass.",
            "Fair trade, medium roast, 100% arabica.",
            "Lightweight, breathable mesh, shock absorption."
        ]
    }
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Data successfully saved to {output_path}")
    return output_path

if __name__ == "__main__":
    load_data()