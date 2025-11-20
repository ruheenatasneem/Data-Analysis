# Data-Analysis
Data Analysis of Image   

📘 Project Documentation: LA-CNN vs Baseline CNN on    CIFAR-10 

1. Project Title
   
Lightweight Attention CNN (LA-CNN) for Image Classification on CIFAR-10 Dataset
________________________________________
2. Objective
   
This project compares two deep-learning models on CIFAR-10: 

1.	Baseline CNN – A simple convolutional network.
   
3.	LA-CNN (Lightweight Attention CNN) – Same CNN backbone + Squeeze-and-Excitation (SE) Attention to improve feature representation without increasing model complexity heavily.
   
The aim is to evaluate whether lightweight attention improves accuracy while maintaining efficiency.
________________________________________
3. Dataset Used: CIFAR-10
   
•	60,000 colored images (32×32) 

•	10 classes (cat, airplane, ship, truck, etc.) 

•	Train: 50,000 images 

•	Test: 10,000 images 

•	Train split → 90% training + 10% validation
________________________________________
4. System Requirements
   
Python Libraries 

torch>=1.10

torchvision>=0.11

torchaudio

numpy 

pandas

matplotlib 

scikit-learn
________________________________________ 

✨ 5. Model Descriptions 

________________________________________
5.1 Baseline CNN Architecture 

A simple CNN with three convolution blocks: 

Conv(3 → 32) + BatchNorm + ReLU + MaxPool 

Conv(32 → 64) + BatchNorm + ReLU + MaxPool 

Conv(64 → 128) + BatchNorm + ReLU + MaxPool 

Flatten → Linear(2048 → 256) → ReLU → Dropout → Linear(256 → 10) 

Properties: 

•	Easy to train 

•	No attention 

•	No adaptive feature recalibration
________________________________________
5.2 SE Attention Block (Lightweight Attention) 

The Squeeze-and-Excitation Block does:

1.	Squeeze
   
Global average pooling → compresses spatial info. 

3.	Excitation
   
Two fully-connected layers → learns importance for each channel. 

5.	Re-weight channels
   
Important channels are strengthened, weak features suppressed. 

Formula: 

attention = sigmoid(FC2(ReLU(FC1(GlobalAvgPool(x)))))
output = x * attention 

________________________________________ 

5.3 LA-CNN Architecture 

Same backbone as baseline CNN, but with attention: 

Conv blocks → SEBlock → Classifier 

Advantages: 

✔ Better feature selection
✔ Lightweight (few parameters)
✔ Higher accuracy 

________________________________________ 

📌 6. Data Preprocessing 

6.1 Augmentation (optional) 

•	RandomHorizontalFlip
•	RandomCrop(32, padding=4)
6.2 Normalization 

mean = [0.4914, 0.4822, 0.4465] 

std  = [0.2470, 0.2435, 0.2616] 

________________________________________ 

🚀 7. Training Pipeline 

________________________________________ 

7.1 Loss & Optimization 

•	Loss: CrossEntropyLoss
•	Optimizer: Adam
•	Scheduler: ReduceLROnPlateau (reduce LR when validation accuracy stalls)
•	Early stopping (optional) 

________________________________________
7.2 Training Steps (Algorithm)
________________________________________
Algorithm: Training LA-CNN / Baseline CNN on CIFAR-10
Input
Model type (baseline or lacnn), epochs, learning rate, batch size, augmentation flag.
________________________________________
Algorithm Steps
Step 1: Set Up
1.	Load device (GPU/CPU).
2.	Set random seed.
3.	Load CIFAR-10 train, val, test splits.
4.	Apply transforms (augmentation + normalization).
________________________________________
Step 2: Select Model
If model == baseline:
    model = BaselineCNN
Else if model == lacnn:
    model = LACNN (with SE attention)
________________________________________
Step 3: Train for each epoch
For epoch = 1 to E:
Training Phase
1.	For each batch:
o	Forward pass
o	Compute loss
o	Backward pass
o	Update weights
2.	Compute training accuracy & loss.
Validation Phase
1.	Disable gradients
2.	Forward pass
3.	Compute validation loss & accuracy
4.	Scheduler step (based on val accuracy)
Save best model
If val_accuracy improved → save weight file.
________________________________________
Step 4: Early Stopping (optional)
If no improvement for patience epochs → stop training.
________________________________________
Step 5: Testing
1.	Load best checkpoint
2.	Compute:
o	test accuracy
o	test loss
o	confusion matrix
o	sample predictions
________________________________________
Step 6: Save Results
•	model_baseline.pth or model_lacnn.pth
•	training plots (training_metrics.png)
•	confusion matrix (confusion_matrix.png)
________________________________________
📊 8. Output Generated
The script automatically saves:
File	Description
best_lacnn.pth	Best model weights
best_baseline.pth	Best baseline weights
results/model_lacnn.pth	Final model + history
results/training_metrics.png	Loss & accuracy curves
results/confusion_matrix.png	Confusion matrix
Console prints	Sample predictions
________________________________________
🆚 9. Comparison: Baseline vs LA-CNN
Feature	Baseline CNN	LA-CNN
Attention	No	Yes (SE Block)
Params	Low	Slightly higher
Accuracy	Good	Higher
Generalization	Medium	Better
Feature Learning	Basic	Channel-wise recalibration
________________________________________
🧠 10. Summary
This project demonstrates that a lightweight attention mechanism (SE Block) significantly improves performance on CIFAR-10 without increasing computational cost drastically.
LA-CNN = Better accuracy + Efficient + Lightweight.
________________________________________


