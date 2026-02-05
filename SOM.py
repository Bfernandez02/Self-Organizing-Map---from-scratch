import numpy as np

_BASE_SIGMA_HALF = np.sqrt(0.25 / (2 * np.log(2)))

np.random.seed(2)


class SOM:
    """Self-Organizing Map (SOM) implementation."""

    def __init__(self, rows, cols, dim, T=2000, alpha=1.0):

        # initialize parameters
        self.rows = rows
        self.cols = cols
        self.dim = dim
        self.T = T
        self.alpha = alpha

        # initialize weights randomly
        self.weights = np.random.rand(rows, cols, dim)

        # grid positions for topology
        self.grid_y = np.tile(np.arange(rows)[:, None], (1, cols))
        self.grid_x = np.tile(np.arange(cols)[None, :], (rows, 1))

        self.sigma = None

    def learning_rate(self, t):
        # exponential decay of learning rate based on time step
        return self.alpha * np.exp(-2.0 * t / self.T)

    def calculate_grid_dist(self, bmu_row, bmu_col):
        # calculate squared grid distance with wrap-around
        dy = np.abs(self.grid_y - bmu_row)
        dx = np.abs(self.grid_x - bmu_col)

        # wrap around edges
        dy = np.minimum(dy, self.rows - dy)
        dx = np.minimum(dx, self.cols - dx)

        return dy ** 2 + dx ** 2

    def topology_neighborhood(self, grid_dist_sq, t):
        # neighborhood function from lecture
        return np.exp(-(t / self.T) * grid_dist_sq)

    def train(self, X, y):
        """Train the SOM with input data X, use labels y for heatmap generation.
        Args:
            X: Input data points (2D numpy array)
            y: Corresponding labels (1D numpy array)
        Returns:
            2D numpy array of heatmap activations
        """
        n = len(X)

        # training loop over T iterations
        for t in range(self.T):
            # pick a random data point
            i = np.random.randint(n)
            data_point = X[i]

            # find best matching unit (BMU)
            distances = np.zeros((self.rows, self.cols))
            for row in range(self.rows):
                for col in range(self.cols):
                    diff = self.weights[row, col] - data_point
                    distances[row, col] = np.sqrt(np.sum(diff ** 2))

            # get BMU coordinates
            index = np.argmin(distances)
            bmu_row = index // self.cols
            bmu_col = index % self.cols

            # calculate neighborhood influence
            grid_dist = self.calculate_grid_dist(bmu_row, bmu_col)
            neighborhood = self.topology_neighborhood(grid_dist, t)

            # get current learning rate
            learning_rate = self.learning_rate(t)

            # update all neuron weights
            for row in range(self.rows):
                for col in range(self.cols):
                    delta = data_point - self.weights[row, col]
                    self.weights[row, col] = self.weights[row, col] + learning_rate * neighborhood[row, col] * delta

        # after training, generate heatmap
        return self.make_heatmap(X, y)

    def make_heatmap(self, X, y):
        """Generate heatmap based on activations for each class.
        Args:
            X: Input data points (2D numpy array)
            y: Corresponding labels (1D numpy array)
        Returns:
            2D numpy array of heatmap activations
        """
        class0_activation = np.zeros((self.rows, self.cols))
        class1_activation = np.zeros((self.rows, self.cols))

        # compute sigma from data if not set
        if self.sigma is None:
            sample_size = min(200, len(X))
            sample_data = X[:sample_size]
            dist_list = []
            for i in range(len(sample_data) - 1):
                diff = sample_data[i] - sample_data[i + 1]
                dist_list.append(np.sqrt(np.sum(diff ** 2)))
            self.sigma = np.mean(dist_list)

        # accumulate activations per class
        for data_point, label in zip(X, y):
            for row in range(self.rows):
                for col in range(self.cols):

                    # compute activation based on distance
                    diff = self.weights[row, col] - data_point
                    dist = np.sqrt(np.sum(diff ** 2))
                    activation = np.exp(-(dist ** 2) / (2 * self.sigma ** 2))

                    # accumulate activation based on class label
                    if label == 0:
                        class0_activation[row, col] += activation

                    # accumulate activation based on class label
                    else:
                        class1_activation[row, col] += activation

        # normalize by class counts
        count0 = np.sum(y == 0)
        count1 = np.sum(y == 1)

        if count0 > 0:
            class0_activation = class0_activation / count0
        if count1 > 0:
            class1_activation = class1_activation / count1

        # compute difference (0=good, 1=bad, so good - bad)
        result = class0_activation - class1_activation

        # scale to [0, 1] range
        min_val = np.min(result)
        max_val = np.max(result)
        if max_val > min_val:
            result = (result - min_val) / (max_val - min_val)

        return result
