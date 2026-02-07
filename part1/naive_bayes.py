import numpy as np
import os
import matplotlib.pyplot as plt


class NaiveBayes(object):
    def __init__(self, num_class, feature_dim, num_value):
        """Initialize a naive bayes model.

        This function will initialize prior and likelihood, where
        prior is P(class) with a dimension of (# of class,)
                that estimates the empirical frequencies of different classes in the training set.
        likelihood is P(F_i = f | class) with a dimension of
                (# of features/pixels per image, # of possible values per pixel, # of class),
                that computes the probability of every pixel location i being value f for every class label.

        Args:
            num_class(int): number of classes to classify
            feature_dim(int): feature dimension for each example
            num_value(int): number of possible values for each pixel
        """

        self.num_value = num_value
        self.num_class = num_class
        self.feature_dim = feature_dim

        self.prior = np.zeros((num_class))
        self.likelihood = np.zeros((feature_dim, num_value, num_class))

    def train(self, train_set, train_label):
        """Train naive bayes model (self.prior and self.likelihood) with training dataset.
                self.prior(numpy.ndarray): training set class prior (in log) with a dimension of (# of class,),
                self.likelihood(numpy.ndarray): traing set likelihood (in log) with a dimension of
                        (# of features/pixels per image, # of possible values per pixel, # of class).
                You should apply Laplace smoothing to compute the likelihood.

        Args:
            train_set(numpy.ndarray): training examples with a dimension of (# of examples, feature_dim)
            train_label(numpy.ndarray): training labels with a dimension of (# of examples, )
        """

        # Calculate prior probability P(class)
        class_counts = np.zeros(self.num_class)
        for c in range(self.num_class):
            class_counts[c] = np.sum(train_label == c)

        # Calculate log of prior probability
        self.prior = np.log(class_counts / len(train_label))

        # Apply Laplace smoothing to calculate likelihood P(Fi = f | class)
        # Laplace smoothing parameter k set to 1
        k = 1

        # Calculate likelihood for each class
        for c in range(self.num_class):
            # Get all training samples of current class
            class_samples = train_set[train_label == c]

            # Calculate likelihood for each feature (pixel)
            for i in range(self.feature_dim):
                # Get all values of current pixel in current class
                pixel_values = class_samples[:, i]

                # Calculate count of each pixel value
                value_counts = np.zeros(self.num_value)
                for val in range(self.num_value):
                    value_counts[val] = np.sum(pixel_values == val)

                # Apply Laplace smoothing and calculate log likelihood
                # P(Fi = f | class) = (count + k) / (total_count + k * num_value)
                total_count = len(class_samples)
                smoothed_counts = value_counts + k
                smoothed_total = total_count + k * self.num_value
                self.likelihood[i, :, c] = np.log(smoothed_counts / smoothed_total)

    def _print_extreme_posteriors(self, test_set, test_label, posterior_matrix):
        """Log test examples with highest and lowest posterior probabilities for each class
        and save them as images in the output directory.
        """
        # Create output directory if it doesn't exist
        os.makedirs("output", exist_ok=True)

        with open("output/log.txt", "w") as f:
            f.write("Extreme Posterior Probabilities for Each Class\n")
            f.write("=" * 60 + "\n\n")

            for c in range(self.num_class):
                f.write(f"Class {c}:\n")
                f.write("-" * 40 + "\n")

                # Get posterior probabilities for current class
                class_posteriors = posterior_matrix[:, c]

                # Find indices of highest and lowest posterior probabilities
                highest_idx = np.argmax(class_posteriors)
                lowest_idx = np.argmin(class_posteriors)

                # Get the actual posterior probabilities (convert from log to probability)
                highest_posterior = class_posteriors[highest_idx]
                lowest_posterior = class_posteriors[lowest_idx]

                f.write(f"Highest posterior probability: {highest_posterior:.6f}\n")
                f.write(f"  - Sample index: {highest_idx}\n")
                f.write(f"  - True label: {test_label[highest_idx]}\n")
                f.write(
                    f"  - Predicted label: {np.argmax(posterior_matrix[highest_idx, :])}\n"
                )

                f.write(f"Lowest posterior probability: {lowest_posterior:.6f}\n")
                f.write(f"  - Sample index: {lowest_idx}\n")
                f.write(f"  - True label: {test_label[lowest_idx]}\n")
                f.write(
                    f"  - Predicted label: {np.argmax(posterior_matrix[lowest_idx, :])}\n"
                )

                f.write(
                    f"Posterior probabilities for highest sample (index {highest_idx}):\n"
                )
                for cls in range(self.num_class):
                    prob = posterior_matrix[highest_idx, cls]
                    f.write(f"  Class {cls}: {prob:.6f}\n")

                f.write(
                    f"\nPosterior probabilities for lowest sample (index {lowest_idx}):\n"
                )
                for cls in range(self.num_class):
                    prob = posterior_matrix[lowest_idx, cls]
                    f.write(f"  Class {cls}: {prob:.6f}\n")

                f.write("\n" + "=" * 60 + "\n\n")

            # Save the highest and lowest posterior probability examples as images
            self._save_extreme_examples_as_images(
                test_set, test_label, posterior_matrix
            )

    def _save_extreme_examples_as_images(self, test_set, test_label, posterior_matrix):
        """Save the test examples with highest and lowest posterior probabilities for each class as images."""
        # Assume the images are 28x28 pixels (common for digit recognition)
        # Try to determine image dimensions based on feature count

        image_size = int(np.sqrt(self.feature_dim))

        for c in range(self.num_class):
            # Get posterior probabilities for current class
            class_posteriors = posterior_matrix[:, c]

            # Find indices of highest and lowest posterior probabilities
            highest_idx = np.argmax(class_posteriors)
            lowest_idx = np.argmin(class_posteriors)

            # Save highest posterior probability example
            self._save_image(
                test_set[highest_idx],
                image_size,
                f"output/class_{c}_highest_posterior_idx_{highest_idx}.png",
                f"Class {c} - Highest Posterior (Idx: {highest_idx}, True: {test_label[highest_idx]}, "
                f"Pred: {np.argmax(posterior_matrix[highest_idx, :])})",
            )

            # Save lowest posterior probability example
            self._save_image(
                test_set[lowest_idx],
                image_size,
                f"output/class_{c}_lowest_posterior_idx_{lowest_idx}.png",
                f"Class {c} - Lowest Posterior (Idx: {lowest_idx}, True: {test_label[lowest_idx]}, "
                f"Pred: {np.argmax(posterior_matrix[lowest_idx, :])})",
            )

    def _save_image(self, image_data, image_size, file_path, title):
        """Save a single image to the specified file path."""
        # Reshape the image data to 2D
        try:
            # Reshape to 2D array
            image_2d = np.reshape(image_data, (image_size, image_size))

            # Create a figure and plot the image
            plt.figure(figsize=(4, 4))
            plt.imshow(image_2d, cmap="gray")
            plt.title(title)
            plt.axis("off")  # Hide axis

            # Save the image
            plt.savefig(file_path, bbox_inches="tight")
            plt.close()  # Close the figure to free memory
        except Exception as e:
            print(f"Error saving image {file_path}: {e}")

    def test(self, test_set, test_label):
        """Test the trained naive bayes model (self.prior and self.likelihood) on testing dataset,
                by performing maximum a posteriori (MAP) classification.
                The accuracy is computed as the average of correctness
                by comparing between predicted label and true label.

        Args:
            test_set(numpy.ndarray): testing examples with a dimension of (# of examples, feature_dim)
            test_label(numpy.ndarray): testing labels with a dimension of (# of examples, )

        Returns:
                accuracy(float): average accuracy value
                pred_label(numpy.ndarray): predicted labels with a dimension of (# of examples, )
        """

        num_test = len(test_set)
        pred_label = np.zeros(num_test)

        # Store posterior probabilities for all test samples and all classes
        posterior_matrix = np.zeros((num_test, self.num_class))

        # Classify each test sample
        for i in range(num_test):
            # Initialize posterior probability (in log space)
            posterior = np.zeros(self.num_class)

            # Calculate posterior probability for each class
            for c in range(self.num_class):
                # Posterior probability = prior probability + sum of all feature likelihoods
                posterior[c] = self.prior[c]

                # Accumulate likelihood for each feature
                for j in range(self.feature_dim):
                    pixel_value = int(test_set[i, j])
                    # Ensure pixel value is within valid range
                    if 0 <= pixel_value < self.num_value:
                        posterior[c] += self.likelihood[j, pixel_value, c]

            # Store posterior probabilities for current sample
            posterior_matrix[i, :] = posterior

            # Select the class with maximum posterior probability as prediction result
            pred_label[i] = np.argmax(posterior)

        self._print_extreme_posteriors(test_set, test_label, posterior_matrix)

        # Calculate accuracy
        correct_predictions = np.sum(pred_label == test_label)
        accuracy = correct_predictions / num_test

        return accuracy, pred_label

    def save_model(self, prior, likelihood):
        """Save the trained model parameters"""

        np.save(prior, self.prior)
        np.save(likelihood, self.likelihood)

    def load_model(self, prior, likelihood):
        """Load the trained model parameters"""

        self.prior = np.load(prior)
        self.likelihood = np.load(likelihood)

    def intensity_feature_likelihoods(self, likelihood):
        """
        Get the feature likelihoods for high intensity pixels for each of the classes,
            by sum the probabilities of the top 128 intensities at each pixel location,
            sum k<-128:255 P(F_i = k | c).
            This helps generate visualization of trained likelihood images.

        Args:
            likelihood(numpy.ndarray): likelihood (in log) with a dimension of
                (# of features/pixels per image, # of possible values per pixel, # of class)
        Returns:
            feature_likelihoods(numpy.ndarray): feature likelihoods for each class with a dimension of
                (# of features/pixels per image, # of class)
        """
        # Convert log likelihood back to original probability
        # Note: We need to convert log probabilities back to original probabilities before summing
        prob_likelihood = np.exp(likelihood)

        # Calculate the sum of probabilities for high intensity pixels (128-255) using vectorized operations
        # Determine valid range to avoid index out of bounds
        start_idx = min(128, likelihood.shape[1])
        end_idx = min(
            256, likelihood.shape[1]
        )  # Up to 256 because it's a closed interval

        # Use NumPy's sum along the value axis (axis=1) to calculate the sum for high intensity pixels
        # This vectorized operation replaces the nested loops
        feature_likelihoods = np.sum(prob_likelihood[:, start_idx:end_idx, :], axis=1)

        return feature_likelihoods
