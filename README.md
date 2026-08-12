# House_price_prediction


This is a project that predicts house prices based on different features. I used Python to write the code. Specifically, I used the pandas library to load and prepare the data, and scikit-learn to build a Linear Regression model.

The data for this project comes from a dataset named Housing.csv.

Here is how the project is organized. It has a clean beginner-friendly structure.
The README.md is the most important file.
The requirements.txt file contains a list of libraries like pandas and scikit-learn.
There is a data folder where the Housing.csv file goes, or you can add a note saying where to download it.
There is an optional notebooks folder for exploration.ipynb if Jupyter was used.
There is an optional model folder for the saved linear_regression.pkl file.
The src folder contains the code split into modules.
Inside src, data_preprocessing.py handles cleaning, converting yes/no values, and the train/test split.
The train.py file handles training the model and calculating MAE/RMSE.
The predict.py file handles loading the model and predicting on a new house.
Finally, the main.py script just calls the functions in order.

To install the required tools, type pip install -r requirements.txt. After that, you can run the code using the main script.
