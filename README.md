# AI & ML Internship - Task 1

## Data Cleaning & Preprocessing

### Objective

The objective of this task is to clean and prepare a raw dataset for Machine Learning.

### Dataset

Titanic Dataset

### Tools Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

### Preprocessing Steps

1. Imported the Titanic dataset using Pandas.
2. Explored the dataset using `head()`, `shape`, `info()`, and `describe()`.
3. Identified missing values in the dataset.
4. Handled missing values using median imputation for Age and mode imputation for Embarked.
5. Removed unnecessary columns such as PassengerId, Name, Ticket, and Cabin.
6. Converted categorical features such as Sex and Embarked into numerical values using one-hot encoding.
7. Visualized outliers using a boxplot.
8. Detected and removed outliers using the IQR method.
9. Standardized numerical features using StandardScaler.
10. Saved the processed dataset as `Titanic-Cleaned.csv`.

### Result

The original Titanic dataset contained 891 rows and 12 columns.

After preprocessing and outlier removal, the final dataset contains 577 rows and 9 columns.

The final dataset contains no missing values.

### Files

* `task1_preprocessing.py` - Python preprocessing script
* `data/Titanic-Dataset.csv` - Original Titanic dataset
* `data/Titanic-Cleaned.csv` - Processed dataset
* `screenshots/outliers_before.png` - Boxplot showing detected outliers

### Conclusion

The Titanic dataset was successfully cleaned and preprocessed by handling missing values, encoding categorical features, detecting and removing outliers, and applying feature scaling. The resulting dataset is ready for further Machine Learning tasks.
