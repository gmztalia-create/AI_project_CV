import numpy as np

def confusion_matrix(prediction, label):
    """
    Author : Milo

    Return a confusion matrix used to calculate the metrics of the model (acuracy, F1 score, ...)

    Colonne = Prediceted class, Rows = Actual class

    Labels are assumed to be 0, 1, 2, ...

    Parameters
    ----------
    - prediction : np.array of predictions of the model
    - label : np.array true label of the datas used for prediction

    Source : 
    - https://www.geeksforgeeks.org/machine-learning/calculating-precision-and-recall-for-multiclass-classification-using-confusion-matrix/ 
    """
    labels = np.unique(label)
    n = len(labels)

    matrix = np.zeros((n,n))
    
    for pred, lab in zip(prediction.astype(int), label.astype(int)) : 
        matrix[lab, pred] += 1 

    return matrix

def micro_averaging(numerator, denominator):
    """
    Author : Milo

    Method used to calculate precision and recall across all classes. It involves summing up the true positives, false positives and false negatives across all classes and then calculating the precision and recall using these total counts.

    Note : in this case Micro Precision (MP) = Micro Recall (MR) (intuitive think about confusion matrix), and F1 = 2(P*P)/(P+P) = 2P^2/2P = P
    => all the metrics are the same

    Parameters 
    ----------
    - numerator : np.array of float
    - denominator : np.array of float

     Source : 
    - https://www.geeksforgeeks.org/machine-learning/calculating-precision-and-recall-for-multiclass-classification-using-confusion-matrix/ 
    """

    denom = np.sum(denominator)
    return np.sum(numerator)/denom if denom != 0 else 0

def macro_averaging(fraction):
    """
    Author : Milo

    Method used to calculate precision or recall across all classes by computing the unweighted mean of the per-class metrics. Each class  contributes equally, regardless of its number of samples.

    Parameters
    ----------
    - fraction : np.array of float

    Source :
    - https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-and-f-measure
    """
    return np.mean(fraction)

def weighted_averaging(fraction, prediction):   
    """
    Author : Milo

    Method used to compute a weighted average of per-class metrics (ex. precision or recall) based on the class distribution in the prediction array. Each class's contribution is weighted by its relative frequency.

    Parameters
    ----------
    - fraction : Array of per-class metric values (ex. precision or recall), assumed to be aligned with the unique labels in `prediction`.
    - prediction : Array of predicted class labels used to compute class frequencies for weighting.

    Returns
    -------
    - weighted_average : The weighted average of the input metrics, normalized by class frequencies.

    Source :
    - https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-and-f-measure
    """

    nb_class = len(fraction)
    all_label = np.arange(nb_class)

    labels, counts = np.unique(prediction, return_counts=True)
    temp = dict(zip(labels, counts))
                                                            # fraction de taille nb_class, car issu de TP, ... avec confusion matrix
    weights = np.array([temp.get(c, 0) for c in all_label], dtype=float) # MAIS weights issu des prédictions donc pas forcément même taille
                                                            # En faisant cette ligne on s'assure de la même taille pour return
    if weights.sum() > 0:
        weights /= weights.sum()

    return np.sum(weights * fraction) # pas besoinde check ordre des weights VS fraction car issu de la confusion matrix donc ordonnné


def accuracy(conf_matrix):
    """
    Author : Milo

    Return the accuracy for all labels, defined as the ratio of correct predictions on the total number of predictions.

    Parameters
    ----------
    - conf_matrix : calculate with the function "confusion_matrix"
    """
    
    return np.sum(np.diag(conf_matrix)) / np.sum(conf_matrix)
 
def recall(conf_matrix, prediction, method):
    """
    Author : Milo

    Return the recall for all labels, measures a model's ability to correctly identify all actual positive cases, defined as TP / (TP + FN).

   Parameters
    ----------
    - conf_matrix : calculate with the function "confusion_matrix"
    - prediction : Array of predicted class labels used to compute class frequencies for weighting.
    - method : method to average the values of the different labels
        - micro
        - macro
        - weight
    """
    TP = np.diag(conf_matrix)
    FN = np.sum(conf_matrix, axis=1) - TP

    if method == "micro" :
        return micro_averaging(TP,TP + FN)
    
    elif method == "macro" : 
        fraction = np.where((TP + FN) == 0, 0, TP / (TP + FN))
        return macro_averaging(fraction)

    elif method == "weight" : 
        fraction = np.where((TP + FN) == 0, 0, TP / (TP + FN))
        return weighted_averaging(fraction, prediction)
    
    else : 
        print("Unknow method")
        return None

def precision(conf_matrix, prediction, method):
    """
    Author : Milo

    Return the precision for all label, measures a model's ability to correctly identify positive predictions, defined as TP / (TP + FP).

    Parameters
    ----------
    - conf_matrix : calculate with the function "confusion_matrix"
    - prediction : Array of predicted class labels used to compute class frequencies for weighting.
    - method : method to average the values of the different labels
        - micro
        - macro
        - weight
    """
    TP = np.diag(conf_matrix)
    FP = np.sum(conf_matrix, axis=0) - TP

    if method == "micro" :
        return micro_averaging(TP,TP + FP) # division par 0 géré dans la fonction
    
    elif method == "macro" : 
        fraction = np.where((TP + FP) == 0, 0, TP / (TP + FP))
        return macro_averaging(fraction)

    elif method == "weight" : 
        fraction = np.where((TP + FP) == 0, 0, TP / (TP + FP))
        return weighted_averaging(fraction, prediction)
    
    else : 
        print("Unknow method")
        return None

def F1_score(conf_matrix, prediction, method):
    """
    Author : Milo

    Return the F1 score for all label, measures the equilibrium between recall and precision.

    Parameters
    ----------
    - conf_matrix : calculate with the function "confusion_matrix"
    - prediction : Array of predicted class labels used to compute class frequencies for weighting.
    - method : method to average the values of the different labels
        - micro
        - macro
        - weight
    """

    TP = np.diag(conf_matrix)
    FP = np.sum(conf_matrix, axis=0) - TP
    FN = np.sum(conf_matrix, axis=1) - TP

    precision_i = np.where((TP + FP) == 0, 0, TP / (TP + FP))

    recall_i = np.where((TP + FN) == 0, 0, TP / (TP + FN))

    F1_i = np.where((precision_i + recall_i) == 0, 0, 2 * precision_i * recall_i / (precision_i + recall_i))

    if method == "micro":
        prec = precision(conf_matrix, prediction, method)
        rec = recall(conf_matrix, prediction, method)
        return 2 * (prec * rec) / (prec + rec)
  
    elif method == "macro":
        return macro_averaging(F1_i)

    elif method == "weight":
        return weighted_averaging(F1_i, prediction)

    else:
        print("Unknown method")
        return None
   