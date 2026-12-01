# Question 3 – AG News Text Classification

## Objective
Build and compare a mean-pooled embedding baseline, a multi-kernel 1D CNN, and an extended character–word feature fusion CNN for AG News text classification.

## Dataset
- AG News dataset
- 120,000 training samples
- 7,600 testing samples
- 4 classes: World, Sports, Business, Sci/Tech

## Models Implemented
1. Mean-Pooled Embedding Baseline
2. Multi-Kernel 1D CNN (kernel sizes 3, 4, 5)
3. Character–Word Feature Fusion CNN

## Results

| Model | Test Accuracy |
|---|---:|
| Mean-Pooled Baseline | 91.42% |
| Multi-Kernel CNN | 91.71% |
| Character–Word Fusion CNN | 91.95% |

## Student-Designed Extension
Character–word feature fusion combines word-level convolution features with character-level convolution features.

## Conclusion
The character–word fusion CNN achieved the highest test accuracy of 91.95%, improving by 0.24 percentage points over the multi-kernel CNN and 0.53 percentage points over the mean-pooled baseline. The improvement is modest, and performance varied across individual classes.
