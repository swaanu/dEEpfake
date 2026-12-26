# Video Deepfake Detection with Spatial and Temporal Attention

This PyTorch project classifies a video using a short sequence of face crops. It looks for visual inconsistencies within each frame and changes in facial features across frames.

## How the model works

1. **Face extraction.** [utils.py](utils.py) uses MTCNN to detect faces. The sampler picks a random starting point and takes six consecutive frames, producing 300 × 300 RGB crops. Scores can vary between runs on the same video.
2. **Feature extraction.** A pretrained Xception backbone converts each crop into a grid of visual features.
3. **Attention.** The [ISTVT model](model.py) applies spatial attention across regions of a face and temporal attention across frames. The default configuration uses 12 transformer blocks and 8 attention heads.
4. **Classification.** A prediction token combines information from the sequence. The inference script applies a sigmoid to its output and labels scores above 0.5 as `FAKE`.

## Train on your own videos

The repository contains the training and inference code. Supply labeled videos for training or a compatible checkpoint for inference.

By default, [dataset.py](dataset.py) reads MP4, AVI, or MOV files from `data/train`, `data/val`, and `data/test`. Create `real` and `fake` subfolders in each split. To change the data location, batch size, or sequence length, edit [config.py](config.py).

```bash
python -m pip install -r requirements.txt
python train.py
```

Training logs loss, accuracy, and validation AUC to TensorBoard. The checkpoint with the highest validation accuracy is saved as `checkpoints/best_model.pth`.

## Run inference

Replace the example paths with a video or folder of videos.

```bash
python inference.py --model checkpoints/best_model.pth --video sample.mp4 --visualize
python inference.py --model checkpoints/best_model.pth --video_dir videos/
```

The first command saves the sampled faces for inspection. The second writes `outputs/detection_report.txt`. The printed score always refers to the **fake** class, so a low score supports the `REAL` label. Check the saved crops before interpreting a score. The sampler can repeat a previous crop or insert a blank image when face detection fails.
