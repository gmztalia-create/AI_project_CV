import numpy as np
import matplotlib.pyplot as plt


########################################################################
############################ Purety criteria ###########################
########################################################################

def entropy(datas):
    """
    retourne l'entropie des données contenues dans data
    """
    possible_values = set(datas)
    occurences  = np.ndarray(len(possible_values))
    for i, v in enumerate(possible_values):
        occurences[i] = len(np.where(datas == v)[0])

    probas = occurences / np.sum(occurences)
    entropy = - np.sum(probas * np.log2(probas))
    
    return entropy 



def cond_entropy(X, Y):
    X_values = list(set(X))
    Y_values = list(set(Y))
    N = len(X)
    Y_dist = dict()
    Y_probas = np.ndarray(len(Y_values))

    for i, v in enumerate(Y_values):
        Y_dist[v] = len(np.where(Y == v)[0]) / N
        Y_probas[i] = Y_dist[v]
 

    XY = np.concatenate((X, Y)).reshape((2, N))

    X_knowing_Y_dist = np.ndarray((len(Y_values), len(X_values)))
    
    for i, y in enumerate(Y_values):
        for j, x in enumerate(X_values):
            X_knowing_Y_dist[i, j] = (len(np.where((XY.T == [x,y]).all(axis=1))[0])) / (N * Y_dist[y])

    X_knowing_Y_dist[X_knowing_Y_dist == 0] = 1 # permet d'éviter des valeurs interdites, fera 0 dans le log 
    inner_sum = np.sum(X_knowing_Y_dist * np.log2(X_knowing_Y_dist), axis = 1)
    cond_entropy = - np.sum(Y_probas*inner_sum)
    return cond_entropy
    

def Gini_index(label, car):
    label_values = list(set(label))
    car_values = list(set(car))
    N = len(label)
    label_car = np.concatenate((label, car)).reshape((2,N))
    G = np.ones(len(car_values))
    car_prop = np.ndarray(len(car_values))
    for i,c in enumerate(car_values):
        occurences = len(np.where(car == c)[0])
        car_prop[i] = occurences / N
        for l in label_values:
            prop = len(np.where((label_car.T == [l, c]).all(axis=1))[0])/ occurences
            G[i] -= (prop * prop) 

    I_G = np.dot(car_prop, G)
    return I_G

    



########################################################################
################### Possible partioner implementations #################
########################################################################





def depth_based_partitioner(datas, sub_dec_tree, depth_threshold):
    partition = np.copy(datas)
    remaining_cars = [i for i in range(partition.shape[1]-1)] # -1 car on exclue le label
    leaf = None
    
    
    for n in sub_dec_tree:
        # key : <col>-<value> , la caractéristique selon laquelle on partitionne et la valeur de cette caractéristique
        key = n[0]
        partition_car = int(key[:key.find("-")])
        remaining_cars.remove(partition_car)
        car_type = type(datas[partition_car, 0])
        partition_val = car_type(key[key.find("-")+1:])
        partition = partition[np.where(partition[:, partition_car] == partition_val)]

    if len(sub_dec_tree) > depth_threshold or len(set(partition[:, -1])) == 1 or len(remaining_cars)==0:
        bins = [i for i in set(partition[:, -1])]
        leaf = None
        leaf_occ = 0
        for i in range(len(bins)):
            occ = np.count_nonzero(partition[:, -1] == bins[i]) 
            if occ > leaf_occ:
                leaf_occ = occ
                leaf = bins[i]

    return partition, remaining_cars, leaf





def purity_based_partitioner(datas, sub_dec_tree, purity_threshold):
    partition = np.copy(datas)
    remaining_cars = [i for i in range(partition.shape[1]-1)] # -1 car on exclue le label
    leaf = None
    
    
    for n in sub_dec_tree:
        # key : <col>-<value> , la caractéristique selon laquelle on partitionne et la valeur de cette caractéristique
        key = n[0]
        partition_car = int(key[:key.find("-")])
        remaining_cars.remove(partition_car)
        car_type = type(datas[partition_car, 0])
        partition_val = car_type(key[key.find("-")+1:])
        partition = partition[np.where(partition[:, partition_car] == partition_val)]

    purity = entropy(partition[:, -1])
    #print("purity : ", purity)
    if purity < purity_threshold or len(set(partition[:, -1])) == 1 or len(remaining_cars)==0:
        bins = [i for i in set(partition[:, -1])]
        leaf = None
        leaf_occ = 0
        for i in range(len(bins)):
            occ = np.count_nonzero(partition[:, -1] == bins[i]) 
            if occ > leaf_occ:
                leaf_occ = occ
                leaf = bins[i]

    return partition, remaining_cars, leaf




def naive_partitioner(datas, sub_dec_tree):
    partition = np.copy(datas)
    remaining_cars = [i for i in range(partition.shape[1]-1)] # -1 car on exclue le label
    leaf = None
    
    
    for n in sub_dec_tree:
        # key : <col>-<value> , la caractéristique selon laquelle on partitionne et la valeur de cette caractéristique
        key = n[0]
        partition_car = int(key[:key.find("-")])
        remaining_cars.remove(partition_car)
        car_type = type(datas[partition_car, 0])
        partition_val = car_type(key[key.find("-")+1:])
        partition = partition[np.where(partition[:, partition_car] == partition_val)]

    if len(set(partition[:, -1])) == 1 or len(remaining_cars)==0:
        bins = [i for i in set(partition[:, -1])]
        leaf = None
        leaf_occ = 0
        for i in range(len(bins)):
            occ = np.count_nonzero(partition[:, -1] == bins[i]) 
            if occ > leaf_occ:
                leaf_occ = occ
                leaf = bins[i]

    return partition, remaining_cars, leaf



########################################################################
######################## Decision Tree & Classificators ################
########################################################################



def Decision_Tree_Generator(datas, partitioner, criteria= "Information mutuelle"):
    """
    Returns a decision tree trained on given datas and strategies, based on ID3 algorithm

    Parameters
    ----------
    datas: ndarray
           Training set with labelized data points
    partitioner: function (datas, partition_history) -> (partition, remaining_caracteristics, leaf_label)
        function that bears the responsability to labelized a partition when it is appropriate. 
        Therefore, you must ensure that it returns a label when :
        - all the datas in the partition hold the same label (pure partition)
        - all the caracteristics have been used, the partition cannot be partitioned further
        - (optional) a criteria is satisfied to trigger a permature labelisation (pre-prunning strategy)

    criteria : string , default="Information mutuelle", "Gini"
                defines the cirteria to use to determine the caracteristics that best discriminates the datas



    Returns
    -------
    Decision_Tree : dict
                    nested dictionnary that represents a decision tree
    """


    if criteria == "Gini":
        chooser = Gini_index
    elif criteria == "Information mutuelle" :
        chooser = cond_entropy
    else :
        print(f"unknown criteria {criteria}, process failed")
        return None


    
    Decision_Tree = dict()


    # initialisation du premier niveau de l'arbre 
    labels = datas[:, -1]
    caracteristics = datas[:, :-1]
    partition = datas

    scores = []
    for i in range(caracteristics.shape[1]):
        scores.append(chooser(labels, caracteristics[:, i]))

    to_choose = np.argmin(scores)

    cars_set = [set(X) for X in caracteristics.T]
    Decision_Tree = dict([(f"{to_choose}-{i}", dict()) for i in cars_set[to_choose]])



    # mise en place de la liste de noeuds à explorer pour effectuer le BFS
    to_expend = [ [  (k, v)  ]  for k, v in Decision_Tree.items()] # chaque liste contient une branche entière permettant 
                                                                   # de garder l'historique des partionnements effectués

    while len(to_expend) != 0 :
        sub_decision_tree = to_expend.pop(0) # sous arbre de décision ainsi que les noeuds parents qui le relient à la racine


        # patitionner l'ensemble de départ suivant l'historique décrit dans sub_decision_tree
        partition , remaining_cars, leaf = partitioner(datas, sub_decision_tree)

        # si le partitioner décide que le dernier partionnement est suffisant, leaf contient le label à associer à cette partition
        if leaf is not None :
            sub_decision_tree[-1][1]["label"] = leaf   # -1       : dernier sous arbre de l'historique , 
                                                       #  1       : valeur = "pointeur" sur cet arbre (0 correspondrait à la clé de cet arbre)
                                                       #  "label" : clé du dernier sous arbre qui contiendra le label au lieu de contenir un sous arbre supplémentaire
            continue 

        # si le partioner décide qu'il n'est pas encore temps de labéliser la partition , il faut la partionner encore d'avantage
        scores = []
        for i in remaining_cars:
            # calcul des scores associés au partitionnement selon chaque caractéristique restantes (ie qui n'on pas encore été utilisés pour partionner)
            scores.append(chooser(partition[:, -1], partition[:, i]))

        # identification de la caractéristique qui minimise le score (ie l'impureté dans la nouvelle partition)
        to_choose = remaining_cars[np.argmin(scores)]

        # creation du sous arbre enfant (fabrication des clés , initialisation avec un dictionnaire vide)
        values = set(partition[:, to_choose])
        for v in values:
            # key : <col>-<value> 
            sub_decision_tree[-1][1][f"{to_choose}-{v}"] = dict()
            new_substree = sub_decision_tree + [(f"{to_choose}-{v}", sub_decision_tree[-1][1][f"{to_choose}-{v}"])]
            to_expend.append(new_substree)   

    return Decision_Tree


def sub_tree_majority_vote(sub_tree:dict):
    """    
    Helper fallback function to choose an appropriate label when a data requires a branch that does not exist in the Decision Tree
    """
    # Gather all the labels
    labels = []
    to_expend = list(sub_tree.items())
    while len(to_expend) != 0 :
        item = to_expend.pop(0)
        if item[0] == "label":
            labels.append(item[1])
        else :
            to_expend.extend(item[1].items())

    # perform the majority vote
    bins = [i for i in set(labels)]
    leaf = None
    leaf_occ = 0
    
    for i in range(len(bins)):
        occ = np.count_nonzero(labels == bins[i]) 
        if occ > leaf_occ:
            leaf_occ = occ
            leaf = bins[i]

    return leaf


def DT_Classificator_Generator(Decision_Tree):
    """
    Returns a classificator function based on the given decision tree
    
    Parameters
    ----------
    Decision_Tree : dict()
                    nested directory that describes the decision tree

    Returns
    -------
    classificator : function that gives the predicted label to a given data point
    """

    def classificator(data):
        new_branch = Decision_Tree
        while True:
            keys = list(new_branch.keys())
            caracteristics = int(keys[0][:keys[0].find("-")])
            val = data[caracteristics]
            new_key = f"{caracteristics}-{val}"
            
            if new_key in new_branch:
                new_branch = new_branch[new_key]
            else :
                return sub_tree_majority_vote(new_branch)
            
            if "label" in new_branch:
                return new_branch["label"]
            
    return classificator




if __name__ == "__main__":
    # hard coded data sets 
    datas = np.array([[0.0, 1.0, 3.0, 1.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 3.0, 4.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 3.0, 1.0, 0.0] , 
                        [0.0, 0.0, 1.0, 3.0, 0.0, 1.0] , 
                        [0.0, 0.0, 2.0, 3.0, 1.0, 0.0] , 
                        [1.0, 1.0, 1.0, 3.0, 0.0, 1.0] , 
                        [0.0, 0.0, 2.0, 4.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
                        [1.0, 2.0, 1.0, 3.0, 0.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 1.0, 1.0, 1.0, 2.0, 0.0] , 
                        [0.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
                        [2.0, 2.0, 3.0, 0.0, 1.0, 1.0] , 
                        [0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
                        [2.0, 2.0, 3.0, 0.0, 1.0, 1.0] , 
                        [0.0, 1.0, 2.0, 2.0, 2.0, 0.0] , 
                        [0.0, 1.0, 2.0, 4.0, 1.0, 0.0] , 
                        [0.0, 0.0, 1.0, 4.0, 1.0, 0.0] , 
                        [2.0, 2.0, 2.0, 0.0, 1.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 1.0, 4.0, 1.0, 0.0] , 
                        [2.0, 2.0, 1.0, 0.0, 1.0, 1.0] , 
                        [0.0, 0.0, 3.0, 1.0, 1.0, 0.0] , 
                        [0.0, 0.0, 1.0, 1.0, 0.0, 1.0] , 
                        [0.0, 1.0, 2.0, 3.0, 2.0, 0.0] , 
                        [0.0, 0.0, 2.0, 3.0, 1.0, 0.0] , 
                        [0.0, 0.0, 3.0, 3.0, 1.0, 0.0] , 
                        [0.0, 0.0, 1.0, 4.0, 0.0, 1.0] , 
                        [0.0, 1.0, 3.0, 2.0, 2.0, 0.0] , 
                        [0.0, 0.0, 1.0, 4.0, 0.0, 1.0] , 
                        [0.0, 0.0, 3.0, 4.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
                        [0.0, 1.0, 3.0, 4.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 0.0, 2.0, 1.0] , 
                        [0.0, 0.0, 1.0, 3.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
                        [2.0, 1.0, 2.0, 0.0, 2.0, 1.0] , 
                        [0.0, 0.0, 3.0, 1.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
                        [2.0, 1.0, 1.0, 1.0, 2.0, 0.0] , 
                        [0.0, 1.0, 1.0, 4.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [0.0, 1.0, 3.0, 1.0, 1.0, 0.0] , 
                        [2.0, 1.0, 1.0, 0.0, 1.0, 1.0] , 
                        [0.0, 0.0, 1.0, 1.0, 0.0, 1.0] , 
                        [2.0, 2.0, 2.0, 0.0, 1.0, 1.0] , 
                        [2.0, 2.0, 1.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 1.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [2.0, 2.0, 0.0, 1.0, 2.0, 1.0] , 
                        [2.0, 2.0, 3.0, 0.0, 1.0, 1.0] , 
                        [0.0, 0.0, 1.0, 2.0, 0.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [2.0, 2.0, 1.0, 0.0, 1.0, 1.0] , 
                        [0.0, 0.0, 2.0, 4.0, 0.0, 1.0] , 
                        [1.0, 0.0, 2.0, 3.0, 0.0, 0.0] , 
                        [0.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
                        [0.0, 0.0, 3.0, 3.0, 1.0, 0.0] , 
                        [0.0, 1.0, 3.0, 3.0, 2.0, 0.0] , 
                        [2.0, 2.0, 3.0, 0.0, 2.0, 1.0] , 
                        [0.0, 0.0, 1.0, 3.0, 1.0, 0.0] , 
                        [2.0, 2.0, 2.0, 3.0, 1.0, 0.0] , 
                        [2.0, 1.0, 1.0, 0.0, 2.0, 1.0] , 
                        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0] , 
                        [0.0, 0.0, 3.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 3.0, 1.0, 0.0] , 
                        [2.0, 2.0, 1.0, 0.0, 1.0, 1.0] , 
                        [0.0, 0.0, 3.0, 2.0, 0.0, 1.0] , 
                        [2.0, 1.0, 3.0, 0.0, 1.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 3.0, 2.0, 0.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
                        [0.0, 1.0, 1.0, 4.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 2.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [1.0, 1.0, 1.0, 1.0, 0.0, 1.0] , 
                        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0] , 
                        [0.0, 0.0, 3.0, 3.0, 0.0, 1.0] , 
                        [1.0, 2.0, 0.0, 1.0, 0.0, 0.0] , 
                        [1.0, 1.0, 0.0, 3.0, 0.0, 0.0] , 
                        [0.0, 0.0, 1.0, 2.0, 0.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [0.0, 1.0, 1.0, 2.0, 2.0, 0.0] , 
                        [0.0, 1.0, 1.0, 3.0, 2.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [2.0, 2.0, 1.0, 0.0, 2.0, 1.0] , 
                        [1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
                        [2.0, 0.0, 2.0, 1.0, 2.0, 1.0] , 
                        [0.0, 1.0, 3.0, 3.0, 2.0, 0.0] , 
                        [0.0, 1.0, 1.0, 2.0, 2.0, 0.0] , 
                        [0.0, 0.0, 1.0, 1.0, 0.0, 1.0] , 
                        [2.0, 1.0, 2.0, 0.0, 1.0, 1.0] , 
                        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0] , 
                        [0.0, 0.0, 1.0, 3.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 3.0, 3.0, 1.0, 0.0] , 
                        [0.0, 0.0, 2.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
                        [0.0, 0.0, 3.0, 2.0, 1.0, 0.0] , 
                        [0.0, 0.0, 3.0, 3.0, 0.0, 1.0] , 
                        [2.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
                        [0.0, 0.0, 2.0, 1.0, 0.0, 1.0] , 
                        [2.0, 1.0, 1.0, 1.0, 2.0, 0.0] , 
                        [2.0, 1.0, 1.0, 3.0, 2.0, 0.0] , 
                        [2.0, 2.0, 1.0, 0.0, 2.0, 1.0] , 
                        [0.0, 0.0, 2.0, 2.0, 0.0, 1.0] , 
                        [0.0, 0.0, 1.0, 4.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [1.0, 1.0, 2.0, 2.0, 0.0, 1.0] , 
                        [1.0, 1.0, 2.0, 4.0, 0.0, 1.0] , 
                        [2.0, 0.0, 1.0, 2.0, 1.0, 1.0] , 
                        [0.0, 1.0, 1.0, 1.0, 2.0, 0.0] , 
                        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0] , 
                        [0.0, 0.0, 3.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
                        [1.0, 0.0, 2.0, 4.0, 0.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 1.0, 3.0, 0.0, 1.0] , 
                        [1.0, 1.0, 1.0, 4.0, 0.0, 1.0] , 
                        [0.0, 0.0, 3.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 2.0, 2.0, 2.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0] , 
                        [0.0, 0.0, 1.0, 1.0, 1.0, 0.0] , 
                        [1.0, 0.0, 2.0, 2.0, 0.0, 0.0] , 
                        [0.0, 0.0, 1.0, 4.0, 1.0, 0.0] , 
                        [0.0, 0.0, 2.0, 4.0, 1.0, 0.0] , 
                        [0.0, 0.0, 2.0, 2.0, 1.0, 0.0] , 
                        [1.0, 2.0, 1.0, 3.0, 0.0, 1.0] , 
                        [0.0, 0.0, 1.0, 4.0, 1.0, 0.0] , 
                        [0.0, 0.0, 2.0, 1.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [2.0, 1.0, 1.0, 0.0, 2.0, 1.0] , 
                        [0.0, 0.0, 3.0, 1.0, 0.0, 1.0] , 
                        [0.0, 1.0, 3.0, 1.0, 1.0, 0.0] , 
                        [0.0, 1.0, 3.0, 3.0, 2.0, 0.0] , 
                        [2.0, 2.0, 1.0, 1.0, 1.0, 0.0] , 
                        [0.0, 0.0, 1.0, 1.0, 0.0, 1.0] , 
                        [0.0, 0.0, 1.0, 2.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 1.0, 2.0, 3.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [0.0, 0.0, 1.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 2.0, 3.0, 2.0, 0.0] , 
                        [0.0, 0.0, 3.0, 2.0, 0.0, 1.0] , 
                        [0.0, 0.0, 2.0, 2.0, 0.0, 1.0] , 
                        [0.0, 0.0, 2.0, 3.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 0.0, 1.0, 1.0] , 
                        [2.0, 2.0, 3.0, 3.0, 1.0, 0.0] , 
                        [2.0, 0.0, 2.0, 1.0, 1.0, 1.0] , 
                        [0.0, 0.0, 1.0, 4.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 3.0, 2.0, 0.0] , 
                        [1.0, 1.0, 2.0, 1.0, 0.0, 1.0] , 
                        [2.0, 2.0, 1.0, 0.0, 2.0, 1.0] , 
                        [0.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
                        [2.0, 2.0, 0.0, 1.0, 1.0, 1.0] , 
                        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0] , 
                        [2.0, 1.0, 3.0, 0.0, 2.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [2.0, 0.0, 2.0, 1.0, 1.0, 1.0] , 
                        [1.0, 1.0, 2.0, 1.0, 0.0, 1.0] , 
                        [0.0, 1.0, 3.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 2.0, 4.0, 0.0, 1.0] , 
                        [1.0, 1.0, 2.0, 1.0, 0.0, 1.0] , 
                        [2.0, 2.0, 3.0, 3.0, 1.0, 0.0] , 
                        [1.0, 1.0, 2.0, 3.0, 0.0, 1.0] , 
                        [2.0, 2.0, 3.0, 3.0, 2.0, 0.0] , 
                        [0.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
                        [1.0, 2.0, 1.0, 3.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 3.0, 1.0, 0.0] , 
                        [1.0, 1.0, 3.0, 0.0, 1.0, 0.0] , 
                        [0.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
                        [0.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 1.0, 1.0, 0.0] , 
                        [0.0, 1.0, 2.0, 4.0, 1.0, 0.0] , 
                        [0.0, 0.0, 2.0, 4.0, 0.0, 1.0] , 
                        [0.0, 0.0, 2.0, 1.0, 0.0, 1.0] , 
                        [1.0, 1.0, 0.0, 3.0, 0.0, 0.0] , 
                        [0.0, 0.0, 3.0, 2.0, 0.0, 1.0] , 
                        [0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
                        [2.0, 1.0, 1.0, 0.0, 2.0, 1.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [0.0, 0.0, 2.0, 4.0, 1.0, 0.0] , 
                        [2.0, 1.0, 2.0, 1.0, 2.0, 0.0] , 
                        [2.0, 2.0, 1.0, 1.0, 1.0, 0.0] , 
                        [2.0, 0.0, 2.0, 1.0, 2.0, 1.0] , 
                        [0.0, 1.0, 2.0, 4.0, 1.0, 0.0] , 
                        [0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
                        [0.0, 0.0, 1.0, 1.0, 0.0, 1.0] , 
                        [1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
                        [2.0, 1.0, 1.0, 0.0, 2.0, 1.0] , 
                        [0.0, 1.0, 1.0, 3.0, 1.0, 0.0]])
    datas_test = np.array([[1.0, 2.0, 1.0, 3.0, 0.0, 1.0] , 
[2.0, 2.0, 0.0, 1.0, 2.0, 1.0] , 
[1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 3.0, 1.0, 1.0] , 
[1.0, 1.0, 1.0, 4.0, 0.0, 1.0] , 
[1.0, 0.0, 2.0, 4.0, 0.0, 0.0] , 
[1.0, 1.0, 1.0, 3.0, 1.0, 1.0] , 
[2.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 0.0, 3.0, 0.0, 0.0] , 
[1.0, 2.0, 1.0, 1.0, 1.0, 1.0] , 
[2.0, 2.0, 3.0, 0.0, 2.0, 1.0] , 
[1.0, 0.0, 2.0, 1.0, 1.0, 1.0] , 
[1.0, 2.0, 1.0, 4.0, 0.0, 1.0] , 
[2.0, 1.0, 3.0, 3.0, 2.0, 0.0] , 
[1.0, 2.0, 3.0, 3.0, 1.0, 1.0] , 
[2.0, 1.0, 1.0, 0.0, 1.0, 1.0] , 
[1.0, 0.0, 2.0, 1.0, 0.0, 0.0] , 
[1.0, 2.0, 2.0, 3.0, 1.0, 1.0] , 
[2.0, 0.0, 3.0, 2.0, 1.0, 1.0] , 
[2.0, 2.0, 2.0, 3.0, 1.0, 0.0] , 
[2.0, 2.0, 2.0, 3.0, 2.0, 0.0] , 
[1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
[2.0, 1.0, 2.0, 0.0, 1.0, 1.0] , 
[1.0, 2.0, 2.0, 2.0, 1.0, 0.0] , 
[2.0, 2.0, 2.0, 3.0, 1.0, 0.0] , 
[2.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
[2.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
[1.0, 1.0, 2.0, 3.0, 1.0, 1.0] , 
[1.0, 1.0, 1.0, 3.0, 1.0, 1.0] , 
[2.0, 1.0, 3.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 1.0, 3.0, 0.0, 1.0] , 
[1.0, 1.0, 0.0, 2.0, 0.0, 1.0] , 
[2.0, 0.0, 2.0, 2.0, 1.0, 1.0] , 
[2.0, 2.0, 2.0, 0.0, 2.0, 1.0] , 
[1.0, 2.0, 1.0, 2.0, 1.0, 0.0] , 
[1.0, 0.0, 0.0, 3.0, 0.0, 1.0] , 
[1.0, 0.0, 2.0, 0.0, 1.0, 1.0] , 
[1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 4.0, 0.0, 1.0] , 
[1.0, 1.0, 0.0, 1.0, 1.0, 0.0] , 
[1.0, 0.0, 0.0, 0.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 0.0, 1.0, 0.0] , 
[2.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 4.0, 0.0, 1.0] , 
[2.0, 2.0, 1.0, 1.0, 1.0, 0.0] , 
[1.0, 1.0, 2.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 3.0, 1.0, 1.0] , 
[1.0, 2.0, 2.0, 3.0, 1.0, 1.0] , 
[0.0, 1.0, 1.0, 4.0, 1.0, 0.0] , 
[2.0, 1.0, 3.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 2.0, 1.0, 0.0, 1.0] , 
[2.0, 2.0, 1.0, 3.0, 1.0, 0.0] , 
[1.0, 1.0, 2.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 3.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 1.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 1.0, 0.0, 1.0] , 
[2.0, 1.0, 3.0, 2.0, 1.0, 0.0] , 
[2.0, 1.0, 2.0, 3.0, 2.0, 0.0] , 
[1.0, 1.0, 2.0, 4.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 1.0, 1.0, 1.0] , 
[1.0, 1.0, 2.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 0.0, 2.0, 0.0, 1.0] , 
[2.0, 1.0, 3.0, 0.0, 2.0, 1.0] , 
[2.0, 0.0, 2.0, 2.0, 1.0, 1.0] , 
[1.0, 1.0, 1.0, 1.0, 0.0, 1.0] , 
[1.0, 1.0, 0.0, 2.0, 0.0, 1.0] , 
[2.0, 2.0, 0.0, 1.0, 1.0, 1.0] , 
[1.0, 2.0, 2.0, 3.0, 1.0, 1.0] , 
[2.0, 2.0, 3.0, 3.0, 2.0, 0.0] , 
[1.0, 1.0, 3.0, 0.0, 1.0, 0.0] , 
[2.0, 1.0, 1.0, 1.0, 2.0, 0.0] , 
[0.0, 0.0, 2.0, 4.0, 0.0, 1.0] , 
[2.0, 2.0, 3.0, 3.0, 1.0, 0.0] , 
[1.0, 1.0, 2.0, 4.0, 0.0, 1.0] , 
[2.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
[1.0, 0.0, 0.0, 3.0, 0.0, 1.0] , 
[1.0, 1.0, 1.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 0.0, 1.0, 0.0] , 
[1.0, 0.0, 2.0, 1.0, 1.0, 1.0] , 
[1.0, 0.0, 2.0, 1.0, 1.0, 1.0] , 
[2.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
[1.0, 2.0, 1.0, 4.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
[2.0, 2.0, 1.0, 1.0, 1.0, 0.0] , 
[1.0, 0.0, 2.0, 1.0, 0.0, 0.0] , 
[1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
[2.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
[1.0, 2.0, 0.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 3.0, 2.0, 1.0, 0.0] , 
[1.0, 2.0, 1.0, 3.0, 0.0, 1.0] , 
[2.0, 1.0, 3.0, 2.0, 1.0, 0.0] , 
[2.0, 2.0, 2.0, 0.0, 2.0, 1.0] , 
[2.0, 1.0, 2.0, 0.0, 2.0, 1.0] , 
[1.0, 0.0, 2.0, 1.0, 1.0, 1.0] , 
[1.0, 1.0, 2.0, 4.0, 0.0, 1.0] , 
[1.0, 1.0, 0.0, 3.0, 0.0, 0.0] , 
[1.0, 0.0, 0.0, 3.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 1.0, 1.0, 1.0] , 
[1.0, 2.0, 1.0, 4.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 3.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 4.0, 0.0, 1.0] , 
[2.0, 1.0, 3.0, 0.0, 2.0, 1.0] , 
[1.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
[2.0, 1.0, 3.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 0.0, 3.0, 0.0, 0.0] , 
[1.0, 1.0, 2.0, 2.0, 0.0, 1.0] , 
[2.0, 2.0, 3.0, 0.0, 2.0, 1.0] , 
[1.0, 1.0, 1.0, 1.0, 0.0, 1.0] , 
[1.0, 2.0, 0.0, 1.0, 1.0, 0.0] , 
[2.0, 1.0, 0.0, 1.0, 2.0, 1.0] , 
[1.0, 1.0, 1.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 0.0, 3.0, 0.0, 0.0] , 
[1.0, 2.0, 1.0, 3.0, 1.0, 1.0] , 
[1.0, 2.0, 2.0, 2.0, 1.0, 0.0] , 
[2.0, 2.0, 2.0, 0.0, 2.0, 1.0] , 
[1.0, 1.0, 2.0, 3.0, 0.0, 1.0] , 
[2.0, 1.0, 1.0, 1.0, 2.0, 0.0] , 
[1.0, 1.0, 2.0, 2.0, 0.0, 1.0] , 
[0.0, 0.0, 1.0, 3.0, 0.0, 1.0] , 
[2.0, 1.0, 1.0, 3.0, 2.0, 0.0] , 
[1.0, 1.0, 3.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 3.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 1.0, 1.0, 1.0] , 
[1.0, 2.0, 2.0, 3.0, 1.0, 1.0] , 
[2.0, 2.0, 1.0, 1.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 3.0, 0.0, 1.0] , 
[1.0, 1.0, 1.0, 0.0, 1.0, 0.0] , 
[1.0, 2.0, 3.0, 3.0, 1.0, 1.0] , 
[2.0, 0.0, 3.0, 2.0, 1.0, 1.0] , 
[1.0, 1.0, 2.0, 2.0, 1.0, 0.0] , 
[1.0, 2.0, 3.0, 3.0, 1.0, 1.0] , 
[1.0, 1.0, 0.0, 1.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 2.0, 1.0, 0.0] , 
[2.0, 2.0, 0.0, 1.0, 2.0, 1.0] , 
[2.0, 2.0, 2.0, 0.0, 1.0, 1.0] , 
[1.0, 0.0, 2.0, 1.0, 1.0, 1.0] , 
[2.0, 2.0, 3.0, 3.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
[2.0, 1.0, 2.0, 0.0, 1.0, 1.0] , 
[1.0, 1.0, 0.0, 1.0, 1.0, 0.0] , 
[1.0, 0.0, 2.0, 1.0, 0.0, 0.0] , 
[1.0, 1.0, 1.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 1.0, 0.0, 1.0] , 
[2.0, 1.0, 3.0, 0.0, 1.0, 1.0] , 
[0.0, 1.0, 1.0, 4.0, 2.0, 0.0] , 
[1.0, 1.0, 1.0, 1.0, 0.0, 1.0] , 
[2.0, 1.0, 3.0, 0.0, 2.0, 1.0] , 
[2.0, 1.0, 3.0, 3.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 3.0, 0.0, 1.0] , 
[1.0, 0.0, 2.0, 1.0, 0.0, 0.0] , 
[1.0, 0.0, 2.0, 0.0, 1.0, 1.0] , 
[1.0, 1.0, 2.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 2.0, 0.0, 1.0, 0.0] , 
[2.0, 1.0, 0.0, 1.0, 2.0, 1.0] , 
[2.0, 0.0, 2.0, 2.0, 1.0, 1.0] , 
[1.0, 2.0, 1.0, 1.0, 0.0, 1.0] , 
[1.0, 1.0, 1.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 4.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 2.0, 0.0, 1.0] , 
[1.0, 2.0, 2.0, 2.0, 1.0, 0.0] , 
[2.0, 1.0, 3.0, 2.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 1.0, 0.0, 1.0] , 
[1.0, 1.0, 2.0, 1.0, 0.0, 1.0] , 
[2.0, 2.0, 1.0, 0.0, 2.0, 1.0] , 
[1.0, 0.0, 0.0, 3.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 1.0, 1.0, 1.0] , 
[1.0, 1.0, 1.0, 1.0, 1.0, 1.0] , 
[1.0, 1.0, 1.0, 4.0, 0.0, 1.0] , 
[1.0, 0.0, 2.0, 1.0, 0.0, 0.0] , 
[1.0, 1.0, 0.0, 2.0, 0.0, 1.0] , 
[0.0, 1.0, 1.0, 1.0, 1.0, 0.0] , 
[1.0, 2.0, 1.0, 3.0, 0.0, 1.0] , 
[2.0, 2.0, 3.0, 0.0, 2.0, 1.0] , 
[2.0, 1.0, 0.0, 1.0, 1.0, 1.0] , 
[1.0, 0.0, 2.0, 2.0, 0.0, 0.0] , 
[1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 3.0, 0.0, 1.0, 0.0] , 
[1.0, 0.0, 2.0, 3.0, 0.0, 0.0] , 
[1.0, 2.0, 1.0, 4.0, 0.0, 1.0] , 
[2.0, 1.0, 1.0, 3.0, 1.0, 0.0] , 
[1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
[2.0, 2.0, 2.0, 3.0, 2.0, 0.0] , 
[1.0, 2.0, 1.0, 3.0, 0.0, 1.0] , 
[1.0, 1.0, 0.0, 2.0, 0.0, 1.0] , 
[1.0, 1.0, 3.0, 0.0, 1.0, 0.0] , 
[1.0, 1.0, 1.0, 4.0, 0.0, 1.0] , 
[1.0, 2.0, 0.0, 2.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 3.0, 1.0, 1.0] , 
[1.0, 2.0, 3.0, 3.0, 1.0, 1.0] , 
[2.0, 1.0, 2.0, 3.0, 2.0, 0.0] , 
[1.0, 2.0, 1.0, 1.0, 0.0, 1.0] , 
[1.0, 2.0, 1.0, 2.0, 0.0, 1.0] , 
[1.0, 0.0, 2.0, 2.0, 0.0, 0.0] , 
[1.0, 1.0, 3.0, 2.0, 1.0, 0.0]])
    
    # ----------------- Example Usage ---------------- #
    
    # creating wrapers for depth and purity based partitioners with given threshold values
    purity_threshold = 0.5
    depth_threshold = 3

    depth_based_partitioner_wrapper = lambda datas, sub_dec_tree : depth_based_partitioner(datas, sub_dec_tree, depth_threshold)
    purity_based_partitioner_wrapper = lambda datas, sub_dec_tree : purity_based_partitioner(datas, sub_dec_tree, purity_threshold)

    # creating decision trees for the three pruning strategies 
    DT_naive = Decision_Tree_Generator(datas, naive_partitioner)
    DT_depth = Decision_Tree_Generator(datas, depth_based_partitioner_wrapper)
    DT_purity = Decision_Tree_Generator(datas, purity_based_partitioner_wrapper)
    print("naive tree : ", DT_naive, "\n")
    print("depth tree : ", DT_depth, "\n")
    print("purity tree: ", DT_purity, "\n")

    # generating the classificators based on these decision trees
    classificator_naive = DT_Classificator_Generator(DT_naive)
    classificator_depth = DT_Classificator_Generator(DT_depth)
    classificator_purity = DT_Classificator_Generator(DT_purity)

    # example usage on one specific data point 
    print("data point : [1.0, 2.0, 1.0, 3.0, 0.0]")
    print("expected label : ", 1.0)
    print("predicted (naive) : ", classificator_naive([1.0, 2.0, 1.0, 3.0, 0.0]))
    print("predicted (depth) : ", classificator_depth([1.0, 2.0, 1.0, 3.0, 0.0]))
    print("predicted (purity) : ", classificator_purity([1.0, 2.0, 1.0, 3.0, 0.0]))

    # example usage on a whole data set (test-set for instance)
    res_naive = np.apply_along_axis(classificator_naive, 1, datas_test[:, :-1]) # :-1 <-- we exclude labels from the datas 
    res_depth = np.apply_along_axis(classificator_depth, 1, datas_test[:, :-1])
    res_purity = np.apply_along_axis(classificator_purity, 1, datas_test[:, :-1])

    # compare the 10 first results
    print("expected : ", datas_test[:10, -1]) # expected labels 
    print("naive    : ", res_naive[:10])
    print("depth    : ", res_depth[:10])
    print("purity   : ", res_purity[:10])



