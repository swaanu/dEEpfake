# Video Deepfake Detection

This PyTorch project uses Xception to extract features from face crops and a transformer to analyze how those features change across video frames.

Install dependencies with `pip install -r requirements.txt` and set `data_root` in [config.py](config.py). Use [train.py](train.py) to train the model and [inference.py](inference.py) to classify videos with a trained checkpoint.
