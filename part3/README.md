# Part 3: Linear Classifier
There are some points on the 2-D plane, some of which are labeled as 1, and others are labeled as 0. Your taskis to find the boundary line that can correctly separate these two categories of points. As in the image shown above, the solid line is the real boundary, and the dashed line is the boundary found by a logistic regression classifier.

Note:
1. You need to achieve a logistic regression classifier for this task. The logistic.py are the only file you need to modify in this section.
2. Although we only do classification on 2-D points in this task, your code should be working on arbitrary dimensions.

**Logistic regression model**

Logisitic regression model, also known as differentiable perceptron, which is as follows:

$$
f(\vec{w}^T\vec{f}) = \text{sigmoid}(\vec{w}^T\vec{f}) = \frac{1}{1 + e^{-\vec{w}^T\vec{f}}}
$$

Note:
1. This logistic regression model is different from the one in the lecture slide. You should implement this one in this task, NOT the one in the slide.
2. The derivative of the sigmoid function is as follows: $f'(x) = f(x)(1 - f(x))$

- **Features**:  The coordinates of every points. Denote the number of points as N, the dimension of coordinates as P, the feature matrix should be P * N.
- **Training**: Achieve the training process of Logistic Regression model. Recall the loss function of logistic regression in lecture slide, which is as follows: (Note: a better measurement would be logistic loss which is not required in this MP. If you are interested, see Logisitic regression here.)

$$
L(y_1, \cdots, y_n, \vec{f_1}, \cdots, \vec{f_n}) = \sum\limits_{i=1}^n (y_i - \text{sigmoid}(\vec{w}^T\vec{f}_i))^2
$$

- **Testing**: The code provided has already achieve the testing process for you. You do NOT need toachieve this. But do Not forget to report the test results on your report.
- **Evaluation**: We repeated the process of training and testing for many times, and take the average training error and testing error as our evaluation of our model. This is also achieved in the skeleton code for you.