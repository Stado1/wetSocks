# Movie Recommendation System
This project uses a neural network recommendation system that predicts movie ratings for users. This project uses the small MovieLens dataset. The goal is to get an as low as possible **root mean squared error (RMSE)** between the predicted ratings and the actual ratings.

### Necessary packages to run this code:
- scikit-learn             1.7.1
- torch                    2.8.0
- pandas                   2.3.2

### How to run the code:
Run the "mrsMain.py" file.


## Workflow
### Data Preprocessing
Before training the model some data exploration and preprocessing is done:
- Check if there are any duplicate movies or reviews.
- Plot histograms of ratings for given movies.
- Rank movies based on popularity (most to least reviewed).
- Rank movies based on rating (highest to lowest average rating).
- Merge different CSV data files from the MovieLens dataset into a single Pandas dataframe.
- Filter out movies with less than 5 ratings.

### Model
The architecture of the model has the following properties:
- Two embedding vectors are used to represent "userId" and "movieId", which are joined into a single input vector.
- A fully connected neural network is used to find more complex relation between users and movies than a simple linear model.
- The output layer has one output neuron that will predict a single rating value.

Different values for embedding vector size and different neural network configurations will be used to figure out the optimal architecture to predict movie ratings.

### Training and Evaluation
- The Adam optimizer was used with a learning rate of 0.001.
- For the loss function mean squared error was used but for validation RMSE was used.
- A batch size of 256 was used.
- Early stopping was used to prevent overfitting, with a patience of 10 epochs.


## Results
The Results for neural networks with an embedding vector size of 32 are:

| Hidden Layer Structure (nodes per layer) | RMSE   |
|------------------------------------------|--------|
| 32                                       | 0.8994 |
| 64                                       | 0.8892 |
| 128                                      | 0.8883 |
| 32-16                                    | 0.8958 |
| 64-32                                    | 0.8894 |
| 128-64                                   | 0.8910 |
| 64-32-16                                 | 0.8866 |
| 128-64-32                                | 0.8851 |


The Results for neural networks with an embedding vector size of 64 are:

| Hidden Layer Structure (nodes per layer) | RMSE   |
|------------------------------------------|--------|
| 32                                       | 0.8983 |
| 64                                       | 0.9011 |
| 128                                      | 0.8945 |
| 32-16                                    | 0.9033 |
| 64-32                                    | 0.8980 |
| 128-64                                   | 0.8915 |
| 64-32-16                                 | 0.9002 |
| 128-64-32                                | 0.8962 |

## Discussion and Future Research
The tables show that there is not a lot of variation between the different neural networks and the embedding vector size. This is probably because a simple neural network is good enough to find all the connections between users and their tastes in movies. A more complex neural network would just find patterns in noise, which is why a smaller embedding vector with a simpler neural network performs slightly better.

This dataset has an average rating of 3.53 and a standard deviation of 1.12. By always only guessing the average rating, the RMSE would be 1.12. So each neural network outperforms just guessing. 

A possible way to improve the system is to feed more data into the neural network, information like movie genres and movie tags can be useful for making predictions. Also bigger neural networks with dropout could be used to improve performance.

