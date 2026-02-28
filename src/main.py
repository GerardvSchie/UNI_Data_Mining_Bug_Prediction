# Gerard van Schie (6585442)
# Max van Huffelen (1714236)
# Berend Dekker (5802954)

from __future__ import annotations
import os
import numpy as np
from sklearn.metrics import confusion_matrix
import math
import numpy.random as rd

# Global properties that hold the settings for a single run
NMIN: int  # Minimum number of elements that must be present in a node before it is allowed to split
MINLEAF: int  # Minimum number of elements that must be present in the children before it is allowed to split
NFEAT: int  # Number of features to check the best split for
ITEMS: np.array  # 2D array. Each row is an item read from the database, complete with values for the attributes
CLASSES: np.array  # List of binary classes of each of the items in order
M: int  # Number of trees to grow using bootstrap sampling


def tree_grow(x: np.array, y: np.array, nmin: int, minleaf: int, nfeat: int) -> Tree:
    """Grows the decision tree using all the samples

    :param x: 2D array where each row contains the attribute values of an item
    :param y: 1D array of binary class labels in a vector of 1's and 0's
    :param nmin: Minimum number of items in leaf before it can be split
    :param minleaf: Number of items that need to move to left and right side
    :param nfeat: Number of features to check on before deciding which parameter to split on
    :return: The decision tree that has been produced by splitting the leafs
    """
    # Set the variables global since they are constant for a tree grow run.
    global NMIN, MINLEAF, NFEAT, ITEMS, CLASSES
    NMIN = nmin
    MINLEAF = minleaf
    NFEAT = nfeat
    ITEMS = x
    CLASSES = y

    # None since the root node has no parent
    return Tree(None, np.arange(len(y)))


def tree_pred(x: np.array, tr: Tree) -> np.array:
    """Predicts the class of item x using the provided classification tree

    :param x: 2D array with attributes of all items (item per row)
    :param tr: The decision tree that has to be used to
    :return: The class of the given items x
    """
    output_list = []
    for item in x:
        output_list.append(tr.predict(item))
    return np.array(output_list)


def tree_grow_b(x: np.array, y: np.array, nmin: int, minleaf: int, nfeat: int, m: int) -> [Tree]:
    """Grows a set of decision tree using bootstrap samples

    :param x: 2D array of attribute values
    :param y: 1D array of binary class labels in a vector of 1's and 0s
    :param nmin: Minimum number of items in leaf before it can be split
    :param minleaf: Number of items that need to move to left and right side
    :param nfeat: Number of features to check on before deciding which parameter to split on
    :param m: Number of decision trees to be grown
    :return: List of M decision trees
    """
    # Set the variables global since they are constant for a tree grow run.
    global NMIN, MINLEAF, NFEAT, ITEMS, CLASSES, M
    NMIN = nmin
    MINLEAF = minleaf
    NFEAT = nfeat
    ITEMS = x
    CLASSES = y
    M = m

    trees = []

    # All the item indices to draw from
    nr_items = len(y)
    item_indices = np.arange(nr_items)
    for _ in range(M):
        # Bootstrap sample is with replacement
        bootstrap_sample = np.random.choice(item_indices, nr_items, replace=True)

        # None since Root node has no parent
        trees.append(Tree(None, bootstrap_sample))

    return trees


def tree_pred_b(x: np.array, trees: [Tree]) -> np.array:
    """Predicts the class of all items in x using a list of decision trees.
    It assigns the items to the class which the majority of the trees predict

    :param x: 2D array with attributes of all items (item per row)
    :param trees: The decision trees created by tree_grow_b
    :return: The classes of the given items x
    """
    classifications = []

    # For each item, predict the binary class based on what the majority of the trees predict
    for item in x:
        forest_classifications = []

        # Add the classification for each tree to the list
        for tree in trees:
            forest_classifications.append(tree.predict(item))

        # Obtain the majority class
        majority_classification = majority_class(forest_classifications)
        classifications.append(majority_classification)

    return np.array(classifications)


def majority_class(y: np.array) -> int:
    """Returns the binary class that has more occurrences in the vector

    :param y: 1D array (vector) with 1's and 0's
    :return: The majority class (0 or 1) that is in the vector
    """
    return int(sum(y) / len(y) >= 0.5)


def impurity(x: np.array) -> int:
    """Calculates the impurity of a binary vector

    :param x: 1D array with Vector
    :return: Impurity of the vector
    """
    p = sum(x) / len(x)
    return p * (1 - p)


def best_split(x: np.array, y: np.array, sum_y: int) -> (float, float):
    """Computes for a list of attribute values and the binary classes the best split possible
    Best split is defined as the largest reduction of impurity, or also the least impurity in both resulting children nodes

    This function is optimized by a simple principle. We know beforehand what all the split values are
    And we know that if we split on A, and then on B where B > A then it will put all values x <= A in and those that are
    x > A && (x > A && x <= B).
    We compute beforehand how many items classified as 1's will be added and how many in total will be added
    when increasing the split value. Then the formula that computes the impurity of both children does not have to
    split the items and do all the sums over the binary classes array each increase.

    :param x: 1D array with values of attributes for each item (column in csv document)
    :param y: 1D array with the binary class values for each item
    :param sum_y: Total numbers of 1's in 'y'
    :return: The best split value and how much impurity is reduced (not absolute impurity)
    """

    # Get all the unique attribute values in sorted order
    x_sorted = np.sort(np.unique(x))
    len_x_sorted = len(x_sorted)

    # If there is only one item then there is no best split
    if len_x_sorted <= 1:
        return None, math.inf

    # Constructs all the possible split points by taking the middle value between each item in de array
    split_points = (x_sorted[:-1] + x_sorted[1:]) / 2
    best_impurity_reduction_value = math.inf
    best_split_value = None

    # From here it is optimized to run quickly
    # Gets the indexes of at which split value the item are added to left hand side
    insert_array = np.searchsorted(x_sorted, x)

    # Keep track of how many items are added in total each increase (freq_items)
    # and how many 1's are added each increase (class_items)
    freq_items = [0] * len_x_sorted
    class_items = [0] * len_x_sorted
    for i in range(len(x)):
        arr_index = insert_array[i]
        freq_items[arr_index] += 1
        class_items[arr_index] += y[i]

    # At the start there are 0 items and no 1's in the left child
    num_smaller_points = 0
    nr_smaller_ones = 0

    # Go through each split point
    for split_point_index in range(len(split_points)):
        # Increase the number of items and number of 1's in left (smaller) side
        num_smaller_points += freq_items[split_point_index]
        nr_smaller_ones += class_items[split_point_index]

        # Not enough to satisfy MINLEAF constraint, increase split point value
        if num_smaller_points < MINLEAF:
            continue

        # If there are not enough items left in the right (greater) side then increasing the split value will
        # not satisfy the MINLEAF constraint either. We exit and thus return the best split found
        num_greater_points = len(y) - num_smaller_points
        if num_greater_points < MINLEAF:
            break

        # Using the number of 1's on the left side and the total number we know how many are on the right-hand side.
        # That makes it an easy algorithmic expression
        first_p = nr_smaller_ones / num_smaller_points
        second_p = (sum_y - nr_smaller_ones) / num_greater_points
        combined_impurity = num_smaller_points * (first_p * (1 - first_p)) + \
            num_greater_points * (second_p * (1 - second_p))

        # Update the best split value if the impurity is lower than the previously best impurity
        if combined_impurity < best_impurity_reduction_value:
            best_impurity_reduction_value = combined_impurity
            best_split_value = split_points[split_point_index]

    # return the best split found by the function
    return best_split_value, best_impurity_reduction_value


class Tree:
    """Tree class for classification tree

    :param self.parent: Parent tree node, is None when it is the root of the Tree
    :param self.left: Left child of the node
    :param self.right: Right child of the node
    :param self.split_feature: Index of the feature that the current node splits on
    :param self.split_value: The value of the feature that splits the items in the node

    :param self.item_indices: Only contains the indices of the items in the node to prevent copying objects
        example: [1,4,5,7,8]
    :param self.item_classes: Binary classes of the items in self.item_indices
        example: [1,0,1,1,0]
    :param self.majority_class: The majority class in the current node
    :param self.gini_index: The impurity of the current node using the gini_index
    """
    def __init__(self, parent: Tree, item_indices: np.array):
        """Creates a tree node with the given items

        :param parent: Parent of the current tree node
        :param item_indices: Indices of the items that are in the current node
        """
        self.parent: Tree = parent
        self.left: Tree = None
        self.right: Tree = None
        self.split_feature: int = None
        self.split_value: float = None

        self.item_indices: np.array = item_indices
        self.item_classes: np.array = CLASSES[item_indices]
        self.majority_class: int = majority_class(self.item_classes)
        self.gini_index: float = impurity(self.item_classes)

        # Immediately splits the child nodes
        self.split()

    def predict(self, x: np.array) -> int:
        """Predict the binary class of the item and return it

        :param x: 1D Array with attributes of item
        :return: Binary class of the item predicted by the tree
        """
        # This is a leaf so return the majority class
        if not self.left:
            return self.majority_class

        # Use the predict function of the left or right child depending on the decision parameter
        if x[self.split_feature] <= self.split_value:
            return self.left.predict(x)
        else:
            return self.right.predict(x)

    # A function that splits the tree into two separate trees
    def split(self) -> None:
        """Function that splits the current tree node into two separate trees
        When splitting it immediately will call the split functions on the child trees because it is called from the
        __init__() function
        """
        # Don't split if there are not enough items
        if len(self.item_indices) < NMIN:
            return

        # Don't split if all items in the node are the same
        if self.gini_index == 0:
            return

        # Variables to maintain information about the best split
        lowest_impurity = math.inf
        best_parameter = None
        best_split_value = None

        # True list of items of the node
        items = ITEMS[self.item_indices]

        # Choose NFEAT features randomly out of the total number of features
        # min for when NFEAT is higher than existing number of features
        nr_features = len(ITEMS[0])
        sum_y = sum(self.item_classes)
        for feature_index in np.random.choice(nr_features, min(nr_features, NFEAT), replace=False):
            # Given the index of the feature, compute the best split given the classes
            # Also provide sum(y) (Number of 1's in y) to enable optimization
            split_value, split_impurity = best_split(items[:, feature_index], self.item_classes, sum_y)

            # If impurity decreases by the split replace the best answer by the current one
            if split_impurity < lowest_impurity:
                best_parameter = feature_index
                best_split_value = split_value
                lowest_impurity = split_impurity

        # All items are identical, splitting is not possible
        if lowest_impurity == math.inf:
            print("All item attributes are identical")
            return

        # Set properties of split in Tree node because they are used for prediction after growing the tree
        self.split_feature = best_parameter
        self.split_value = best_split_value

        # Divide the items over left and right child based on their split attribute value
        self.left = Tree(self, [index for index in self.item_indices if ITEMS[index, best_parameter] <= best_split_value])
        self.right = Tree(self, [index for index in self.item_indices if ITEMS[index, best_parameter] > best_split_value])

    def print_tree(self) -> None:
        """Prints the tree in a readable format using an interactive mode"""
        print('---- ---- ----')
        print(f'feature: {self.split_feature}, value: {self.split_value}')
        print(f'majority class: {self.majority_class}, 0s: {len(self.item_classes) - sum(self.item_classes)}, 1s: {sum(self.item_classes)}')
        if self.left is None: 
            print(f'majority class: {self.majority_class}, gini index: {self.gini_index}')
        else:
            navigation_char = navigate_prompt(self)
            if navigation_char == 'l':
                self.left.print_tree()
            elif navigation_char == 'r':
                self.right.print_tree()
            elif navigation_char == 'p' and self.parent:
                self.parent.print_tree()
            else:
                raise Exception("Should not be possible to access p if there is no parent")


def navigate_prompt(tree_node: Tree) -> chr:
    """Prompt the user to enter their next navigation

    :param tree_node: Current location the user is navigating to
    :return: Navigation parameter typed by the user
    """
    if tree_node.parent:
        prompt = 'go to left child (l) or right child (r) or parent(p)?'
    else:
        prompt = 'go to left child (l) or right child (r)?'

    # Prompt user
    user_input = input(prompt).lower()

    # Return navigation value if it was valid, otherwise re-prompt the user
    if user_input == 'l' or user_input == 'r':
        return user_input
    elif user_input == 'p' and tree_node.parent:
        return user_input
    elif user_input == 'p' and not tree_node.parent:
        print("please enter 'l' or 'r'")
    else:
        print("please enter 'l' or 'r' or 'p'")

    return navigate_prompt(tree_node)


def main_part_1() -> None:
    """Runs part 1 of the assignment and predicts all the classes"""
    # Read credit data
    credit_data = np.genfromtxt('data/credit.txt', delimiter=',', skip_header=True)
    data = np.delete(credit_data, -1, axis=1)
    classes = credit_data[:, -1]
    # Grow the tree
    tree = tree_grow(data, classes, 1, 1, 5)
    # Print the predictions
    print(tree_pred(data, tree))


def main_part_2(analysis: int) -> None:
    """Trains on the eclipse dataset (2.0) and predicts using the testset (3.0)
    Prints the result in a confusion matrix

    :param analysis: Analysis number, corresponding with the analysis number of the assignment description
    """
    # Read training data
    training_path = 'data/eclipse-metrics-packages-2.0.csv'
    test_path = 'data/eclipse-metrics-packages-3.0.csv'

    # Sanity check that they exist
    if not os.path.exists(training_path):
        raise FileNotFoundError(f"File at path {os.path.abspath(training_path)} not found")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"File at path {os.path.abspath(test_path)} not found")

    # Training
    training_data = np.genfromtxt(training_path, delimiter=';', skip_header=True)
    training_feature_data = training_data[1:, 2:44]
    training_feature_data = np.delete(training_feature_data, 1, axis=1)
    training_classes = training_data[1:, 3]
    training_classes = np.array([min(item, 1) for item in training_classes])

    # Depending on the analysis one of the two is populated
    classification_tree = None
    classification_trees = None

    if analysis == 1:
        classification_tree = tree_grow(training_feature_data, training_classes, nmin=15, minleaf=5, nfeat=41)
    elif analysis == 2:
        classification_trees = tree_grow_b(training_feature_data, training_classes, nmin=15, minleaf=5, nfeat=41, m=100)
    elif analysis == 3:
        classification_trees = tree_grow_b(training_feature_data, training_classes, nmin=15, minleaf=5, nfeat=6, m=100)
    else:
        raise Exception("analysis has to be one of [1 2 3]")

    # Testing
    test_data = np.genfromtxt(test_path, delimiter=';', skip_header=True)
    test_feature_data = test_data[:, 2:44]
    test_feature_data = np.delete(test_feature_data, 1, axis=1)
    true_classes = test_data[:, 3]
    true_classes = np.array([min(item, 1) for item in true_classes])

    if analysis == 1:
        predicted_classes = tree_pred(test_feature_data, classification_tree)
    elif analysis == 2 or analysis == 3:
        predicted_classes = tree_pred_b(test_feature_data, classification_trees)
    else:
        raise Exception("analysis has to be one of [1 2 3]")

    # Prints confusion matrix
    tn, fp, fn, tp = confusion_matrix(true_classes, predicted_classes).ravel()
    print((tn, fp))
    print((fn, tp))


def main_pima_set():
    """The quick verification for whether the implementation is correct
    Prints the confusion matrix given the training set
    """
    pima_data = np.genfromtxt('data/pima.txt', delimiter=',', skip_header=True)
    data = np.delete(pima_data, -1, axis=1)
    true_classes = pima_data[:, -1]
    # Grow the tree
    tree = tree_grow(data, true_classes, nmin=20, minleaf=5, nfeat=8)
    predicted_classes = tree_pred(data, tree)

    # Confusion matrix with the results
    tn, fp, fn, tp = confusion_matrix(true_classes, predicted_classes).ravel()
    print((tn, fp))
    print((fn, tp))


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    # Part 1
    main_part_1()

    # Part 2
    main_part_2(1)
    main_part_2(2)
    main_part_2(3)

    # Pima set
    main_pima_set()
