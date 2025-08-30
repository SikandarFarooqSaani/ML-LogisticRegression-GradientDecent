# Logistic Regression from Scratch using Gradient Descent

In the previous projects we tried to use the **perceptron trick** and later added the **sigmoid function** to improve the line separation.  
However, both our lines were way off from the scikit-learn Logistic Regression line.  

To fix this, we needed to actually **reduce the loss function** using the method of **Gradient Descent**.  
This project implements Logistic Regression from scratch with Gradient Descent and compares it with scikit-learn’s Logistic Regression.

---

## Steps of the Project

### 1. Data Creation
- Used `sklearn.datasets.make_classification` to create:
  - 100 samples  
  - 2 features  
  - 2 classes  
- Plotted the dataset to check if it was linearly separable.  

📷<img width="825" height="505" alt="download" src="https://github.com/user-attachments/assets/fc2967df-a89e-4cdc-854b-4f66942263cf" />


---

### 2. Logistic Regression (Scikit-learn)
- Imported Logistic Regression with:
  - `solver = "sag"`  
  - `penalty = None` (since default is L2 regularization)  
- Trained the model and got:
  - Coefficients = **[4.88, 0.22]**  
  - Intercept = **5.808**  

- Calculated slope and intercept of decision boundary using:
  - `m = -a / b`  
  - `c = -c / b`

---

### 3. Logistic Regression from Scratch (Gradient Descent)
- Made a custom function `gd(x, y)` with these steps:
  - Inserted a row of **1s at index 0** of `x` for the intercept (`w0`).  
  - Initialized weights with zeros of the same size as features.  
  - Set learning rate = **0.5**.  
  - Ran a loop for **5000 iterations**:  
    - Calculated `ŷ (y-hat)` = `sigmoid(x · weights)`.  
    - Updated weights with formula:  
      ```
      weights = weights + lr * (y - y_hat) * x / n_samples
      ```
  - Returned:
    - **Intercept** = `weights[0]`  
    - **Coefficients** = remaining weights  

---

### 4. Comparison
- Plotted the decision boundary line of:
  - Logistic Regression from scikit-learn  
  - Logistic Regression from scratch (Gradient Descent)  

📷 *<img width="825" height="511" alt="download (1)" src="https://github.com/user-attachments/assets/acbfc40c-615c-4ef9-82fa-c10815ce5e6f" />


- Both lines overlapped, showing that our implementation matches sklearn’s.  
- This means sklearn also uses **Gradient Descent on the loss function** (with optimized solvers) to find the best output.

---

## Results
- Successfully implemented Logistic Regression from scratch using Gradient Descent.  
- Verified that results are the same as scikit-learn’s Logistic Regression.  

---

## Learning Outcome
- Perceptron and Sigmoid alone cannot match Logistic Regression’s accuracy.  
- Logistic Regression requires **minimizing the Log Loss function** with **Gradient Descent**.  
- Confirmed the correctness of our implementation by comparing with scikit-learn’s model.

---
