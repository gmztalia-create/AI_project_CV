#----------------------------------------------------
#Projet arbre de décision du cours intelligence artificielle principe et méthode
#Groupe B
#18-29.12.2025
#Module d'outils pour arbre de décision
#Auteur Daniel Nissille
#implémentation du systme de gestion des valeurs manquante numériques.
#Ajout de la sérialisation du traitement pour le midpoint et les méthodes binning
#26 ajout de meilleures description des fonctions avec l'explication de tous les paramètres.
#27 travail sur le midpoint
#28 implémentation du pipeline et découverte de problèmes avec midpoint
#29 réglage des problèmes et simplification de l'appel de la méthode midpoint.
#----------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from extract import *

'''
#Il ne faut pas corriger les valeurs manquantes avant de splitter en test et train
#pour éviter le data leakage
def load_csv(filename, missing_values="NA"):
    """
    deprecated utiliser la fonction de Milo à la place
    Charge un CSV/TXT avec colonnes numériques et texte.
    on numpyalise les NA et NaN
    retourne data_array un tableau 2D de type numpy.array
    
    """
    datalist=[]
    with open(filename,'r',encoding='utf-8-sig') as file:
        header=file.readline().strip().split(',')
        for line in file:
            parts=[x.strip().strip('"') for x in line.strip().split(',')]
            datalist.append(parts)

    data_array=np.array(datalist,dtype=object)
    n_cols=data_array.shape[1]

    #détection des colonnes numériques
    for i in range(n_cols):
        col=data_array[:,i]
        is_numeric=True

        for var in col:
            if var != missing_values:
                try:
                    float(var)
                except:
                    is_numeric=False
                    break

        if is_numeric:
            new_col=[]
            for var in col:
                if var == missing_values:
                    new_col.append(np.nan)
                else:
                    new_col.append(float(var))
            data_array[:,i]=new_col
    
    return data_array
'''
#----------------Outils pour le split du train et du test et le retrait des valeurs manquantes--------------------------
def define_train_test(data_array,percent=0.2,seed=88):
    """
    Sépare un jeu de donnée numpy 2D en deux jeux de données: train et test.
    -----------params-----------
    data_array: est le retour de load_csv (un tableau 2D numpy).
    percent: indique le pourcentage du jeu de donnée data_array à faire partie du test.
    
    -> retourne: train_array, test_array
    """
    rng=np.random.default_rng(seed)
    n=data_array.shape[0]

    #permutation aléatoire des indices
    indices=rng.permutation(n)

    #taille du tableau de test
    n_test=int(n*percent)
    test_index=indices[:n_test]
    train_index=indices[n_test:]

    test_array=data_array[test_index]
    train_array=data_array[train_index]

    return train_array,test_array

def are_continuous_cols(data, max_cat=10):
    '''
    Renvoi la liste des indexes pour les variables déterminées continues du tableau d'entrée.
    Le résultat de cette fonction est utilisé avant le retrait des valeurs manquantes et pour la sélection automatique des discrétisations.
    -----------params-----------
    data: est un tableau 2D de type numpy.
    max_cat: Le seuil max pour être jugée discret, il s'agit de votre colonne à valeurs discrètes avec le plus grand nombre de catégorie.
 
    -> Retourne list[Bool]: une liste ou chaque indexe indique à la même position si la colonne de data était continue (True) ou pas (False).
    exemple [False,False,True,True] indiquera que vos deux premières colonnes sont discrètes et les deux dernières continues. 
    '''
    X=np.asarray(data)
    is_continuous_index=[]

    for i in range(X.shape[1]):
        col=X[:, i]
        #Supprimer np.nan et valeurs 'NA' #vieille version mais fonctionne toujours quand même, seul np.isnan(v) est important
        col_clean=[v for v in col if v not in ('NA', None) and not (isinstance(v, float) and np.isnan(v))]
        
        #cas colonne vide, ne devrait théoriquement jamais arriver
        if len(col_clean)==0:
            is_continuous_index.append(False)
            continue

        #Conversion en float
        try:
            col_float=np.array([float(v) for v in col_clean])
        except:
            is_continuous_index.append(False)
            continue
        if len(np.unique(col_float)) > max_cat:
            is_continuous_index.append(True)
        else:
            is_continuous_index.append(False)
    
    return is_continuous_index

def manage_TEST_missing_val(data_test,param_for_test):
    '''
    Permet de remplacer les valeurs manquantes du data test en utilisant l'information du data train.
    '''
    data_new=data_test.copy()
    for i,fill_val in enumerate(param_for_test):
        if fill_val is None:
            continue
        col=data_new[:,i]
        mask=(np.isnan(col))
        col[mask]=fill_val
        data_new[:,i]=col
    return data_new

def manage_TRAIN_missing_values(data_train,data_test,max_cat=10,numeric_strategy="mean",seed=42):
    """
    Note cette version considère une version entièrement numérique.
    Remplace les valeurs manquantes np.nan dans un numpy array
    Si numériques: par la moyenne ou la médiane
    Si catégoriques: par le mode avec un tirage aléatoire si égalité.
    -----------params-----------
    data: est un tableau 2D de type numpy.
    max_cat: Le seuil max pour être jugée discret, il s'agit de votre colonne à valeurs discrètes avec le plus grand nombre de catégorie.
    
    -> retourne le jeu de donnée train et test nettoyés des valeurs manquantes et une liste de booléens en fonction des colonnes continues ou pas.
    """
    rng=np.random.default_rng(seed)
    data_new_train=data_train.copy()
    
    is_continuous=are_continuous_cols(data_train,max_cat)#détermine les colonnes continues
    params_for_test=[]
    n_cols=data_train.shape[1]

    for i in range(n_cols):
        col=data_new_train[:,i]

        #colonne continue?
        if is_continuous[i]:
            col_float=col.astype(float)
            mask=np.isnan(col_float)

            valide_vals=col_float[~mask]
            if len(valide_vals)==0:
                params_for_test.append(None)
                continue
            
            if numeric_strategy=="mean":
                fill_val=float(np.mean(valide_vals))
            elif numeric_strategy=="median":
                fill_val=float(np.median(valide_vals))
            else:
                raise ValueError("Votre stratégie doit être 'mean' ou 'median'.")
            
            col_float[mask]=fill_val
            data_new_train[:, i]=col_float
            params_for_test.append(fill_val)

        #sinon catégorique
        else:
            mask=(np.isnan(col))
            valide_vals=col[~mask]#prend l'inverse des colonnes sélectionnées par le mask ici les val non manquante
            #valide_vals=col[np.logical_not(mask)]
            if len(valide_vals)==0:
                params_for_test.append(None)
                continue

            values,counts=np.unique(valide_vals, return_counts=True)
            modes=values[counts==counts.max()]
            
            fill_val=rng.choice(modes)
            col[mask]=fill_val
            data_new_train[:, i]=col
            params_for_test.append(fill_val)
        
    #application des paramètres mesurer sur le train au test
    data_new_test=manage_TEST_missing_val(data_test,params_for_test)
    return data_new_train,data_new_test,is_continuous#is_continuous va reservir

#---------------------------------------------------graphical tools-----------------------------------------------
def print_tree(tree, prefix="",is_last=True):
    '''
    implémentation effectuée avec l'aide de chatgpt.
    affichage d'un decision tree sous format dict de dict en utilisant la notation classique dendroscope.
    -----------params-----------
    tree: L'arbre de décision en dictionnaire de dictionnaire construit par la méthode d'Yvan (nomé res_tree normalement)
    '''
    #cas feuille
    if isinstance(tree,dict) and "label" in tree:
        print(prefix+("|_" if is_last else "|-")+ f"label={tree['label']}")
        return
    keys=list(tree.keys())
    for i,key in enumerate(keys):
        last=(i==len(keys)-1)

        #Affichage du split courant
        print(prefix+("|_ " if last else "|- ")+str(key))
        #Préfixe enfant
        new_prefix=prefix+("   " if last else "|  ")
        #Appel récursif
        print_tree(tree[key], new_prefix, last)



def check_analysis(data_train,data_test,list_cols_cont,discretization_params):
    '''
    Cette fonction est un petit outil de vérification permettant de bien vérifier que la discrétisation a fonctionnée.
    '''
    n_cols=data_train.shape[1]
    for col in range(n_cols):
        print("--TRAIN--")
        print("Val unique pour train col",col,":", np.unique(data_train[:, col], return_counts=True))
        print("--TEST--")
        print("Val unique pour test col",col,":", np.unique(data_test[:, col], return_counts=True))
        if list_cols_cont[col]:
            print(f"intervalles={discretization_params[col]}")
    print("--------------------------TEST END---------------------------------------")


def plot_discretizationV1(data_train,data_train_discretized,col_continuous_index,dict_list_cat_cut,dictval):
    '''
    Permet de plotter la différences de répartition d'une colonne avant et après discrétisation conteneurisation.
    -----------params-----------
    col_continuous_index: est le numéro d'index de la colonne continue à représenter.
    dict_list_cat_cut: est le dictionnaire utilisé lors de la découpe en intervalle cf description "serial_binning_discretizor"
    dictaval est l'indexe du dictionnaire correspondant à la colonne continue considérée. 
    Il permet de considérer la liste de catégorie associée.
    
    Petit exemple: si la colonne continue considérée est la deuxième des colonnes continue du tableau, 
    alors col_continuous_index=4 dans le cas des pingouins et dictval prend le deuxième index du dictionnaire soit 1
    ou dict_list_cat_cut={0:[0,1,2,3],1:[0,1,2,3],2:[0,1,2,3],3:[0,1,2,3]}  
	'''

    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    #plt.subplot(n_lignes, n_colonnes, index) l'inde permettant de décider entre côté gauche droite.
    plt.hist(data_train[:, col_continuous_index].astype(float),bins='auto',color='skyblue',edgecolor='black')
    plt.title("Avant discrétisation variable continue")
    plt.xlabel("Valeurs continues")
    plt.ylabel("Fréquence")

    #après discrétisation
    plt.subplot(1,2,2)
    nb_bins=len(dict_list_cat_cut[dictval])
    plt.hist(data_train_discretized[:, col_continuous_index].astype(float),bins=np.arange(nb_bins+1),color='salmon',edgecolor='black')
    plt.title("Après discrétisation variable catégorique")
    plt.xlabel("Label des bins")
    plt.ylabel("Fréquence")

    plt.tight_layout()
    plt.show()

#------------------------------------------------------méthodes de discrétisation dites de conteneurisation ou bining-------------------------------------------
#doc fonction numpy digitize: https://numpy.org/devdocs/reference/generated/numpy.digitize.html
#fonctionne si les valeurs sont à peu près également régulièrement réparties
def discretize_equalwidth(data_train,continuous_col_index,list_cat_cut):
    """
    Discrétise une colonne aux valeurs continues en intervalles de même largeur
    (méthode intervalle égale avec largeur=max-min/k).  
    -----------params-----------
    data: est un tableau numpy
    continuous_col_index: l'index de la colonne continue
    list_cat_cut: Liste des catégories voulue.
    p.ex [0,1,2,3] permettra de couper la colonne continue en 4 sous intervalles.

    ->Cette fonction retourne un numpy array des données discrétisées et un numpy array d'intervalle pour le test.
    """
    cont_values=data_train[:, continuous_col_index].astype(float)
    imin=cont_values.min()
    imax=cont_values.max()
    #largeur des intervalles
    k=len(list_cat_cut)
    #width=(imax-imin)/k
    borders=np.linspace(imin,imax,k+1)#génère automatiquement les bornes des intervalles (imax-imin)/k.
    idx=np.digitize(cont_values,borders,right=False)-1#trouve dans quel intervalle se trouve chaque valeur.
    idx=np.clip(idx,0,k-1)#permet de sécuriser la variable si elle est égale à imax pour éviter de créer un intervalle en plus
    
    #conversion en label
    #discretized_col=np.array([list_cat_cut[i] for i in idx], dtype=object)#chaque indice d'intervalle est associé à son label.
    discretized_col=np.array([list_cat_cut[i] for i in idx], dtype=float)

    data_new=data_train.astype(object)
    data_new[:,continuous_col_index]=discretized_col
    
    return data_new,borders

#Si on veut des intervalles avec la même proportion d'échantillons
#L'entropie est sensible aux colonnes avec des catégories rares ou des intervalles déséquilibrés.
#Robuste aux distributions non normales mais peut casser les effets de groupe avec classe si coupe au mauvais endroit.
def discretize_equal_frequency(data_train,continuous_col_index,list_cat_cut):
    """
    Discrétise une colonne aux valeurs continues en intervalles contenant
    le même nombre d'échantillons (méthode quantiles).
    Cette fonction retourne un numpy array des données discrétisées et un numpy array d'intervalle pour le test.
    -----------params-----------
    data: est un tableau numpy
    continuous_col_index: l'index de la colonne continue
    list_cat_cut: Liste des catégories voulues.
    p.ex [0,1,2,3] permettra de couper la colonne continue en 4 sous intervalles.

    ->Cette fonction retourne un numpy array des données discrétisées et un numpy array d'intervalle pour le test.
    """
    cont_values=data_train[:, continuous_col_index].astype(float)
    k=len(list_cat_cut)#nombre de catégories entrées par l'utilisateur.
    quantiles=np.linspace(0,1,k+1)#défini les positions proportionelles dans le tri des données
    #quantile trie les valeurs, calcul la position dans le tableau
    #autour de la position et fait une interpolation linéaires entre elles. (donc estime la distance)
    borders=np.quantile(cont_values,quantiles)#trie les données et coupe selon des position proportionelles
    #Ici chaque intervalle contient environ n/k valeurs.
    idx=np.digitize(cont_values,borders,right=False)-1#trouve dans quel intervalle se trouve chaque valeur.
    idx=np.clip(idx,0,k-1)#permet de sécuriser la variable si elle est égale à imax pour éviter de créer un intervalle en plus

    #conversion en label
    #discretized_col=np.array([list_cat_cut[i] for i in idx], dtype=object)#chaque indice d'intervalle est associé à son label.
    discretized_col=np.array([list_cat_cut[i] for i in idx], dtype=float)

    data_new=data_train.astype(object)
    data_new[:,continuous_col_index]=discretized_col

    return data_new,borders

def apply_binning_discretization_to_test(data_test,continuous_col_index,list_cat_cut,borders):
    '''
    Applique la discrétisation pour une colonne sur le test à partir de discretize_equal_frequency ou equal_width.
    cf description "serial_binning_discretizor"
    '''
    cont_values=data_test[:, continuous_col_index].astype(float)
    k=len(list_cat_cut)#nombre de catégories entrées par l'utilisateur.
    idx=np.digitize(cont_values,borders,right=False)-1#trouve dans quel intervalle se trouve chaque valeur.
    idx=np.clip(idx,0,k-1)#permet de sécuriser la variable si elle est égale à imax pour éviter de créer un intervalle en plus
    labels=np.asarray(list_cat_cut,dtype=float)
    discretized_col=labels[idx]
    data_test_new=data_test.copy()
    data_test_new[:,continuous_col_index]=discretized_col
    return data_test_new

def serial_binning_discretizor(data_train,data_test,continuous_col_index_list,dict_list_cat_cut,discretizor=discretize_equalwidth):
    '''
    Effectue la discrétization de toutes les colonnes continues du train et applique les intervalles calculés aux colonnes du test.
    -----------params-----------
    continuous_col_index_list: est une liste de booléens dans l'ordre des colonnes du train indiquant si continue=True
    discretizor: doit être définit entre discretize_equalwidth ou discretize_equal_frequency .
    dict_list_cat_cut: est un dictionnaire contenant les liste des labels à appliquer à chaque colonne continue.
    par exemple: dict_list_cat_cut={0:[0,1,2,3],1:[0,1,2,3],2:[0,1,2,3],3:[0,1,2,3]}
    
	-> retourne les données du train et test discrétisées ainsi que les paramètres utilisés pour la discrétisation.
    '''
    data_train_new=data_train.copy()
    data_test_new=data_test.copy()
    binning_params={}#stockage des paramétres 

    dictval=0
    n_cols=data_train.shape[1]
    for col in range(n_cols):
        if continuous_col_index_list[col]:#si c'est continue
            labels=dict_list_cat_cut[dictval]#prend le nom de la catégorie
            dictval+=1
            #gestion du train
            data_train_new,borders=discretizor(data_train_new,col,labels)
            #stockage
            binning_params[col]={"borders":borders,"labels":labels}
            
            data_test_new=apply_binning_discretization_to_test(data_test_new,col,labels,borders)

    data_train_new=np.array(data_train_new,dtype=float)
    data_test_new=np.array(data_test_new,dtype=float)

    #réutilisation sans lancer la fonction à chaque fois for col, params in binning_params.items():
    #X_new=apply_binning_discretization_to_test(X_new,col,params["labels"],params["borders"])
    return data_train_new,data_test_new,binning_params


#-----------------------méthodes de discrétisation dites supervisées la classe entre en compte-------------------------------------------
"""
#Source de la démarche Alice Gao
1. Sort the instances according to the real-valued feature.
2. Possible split points are values that are midway between two adjacent values that are
different.
3. Suppose that the feature changes from X to Y . Should we consider (X + Y )/2 as a
possible split point?
4. Let LX be all the labels for the examples where the feature takes the value X.
5. Let LY be all the labels for the examples where the feature takes the value Y .
6. If there exists a label a (appartenant à) LX and a label b (appartenant à) LY such that a != b, then (X + Y )/2 is a
possible split point.
7. Determine the expected information gain for each possible split point and choose the
split point with the largest gain.

"""
def entropy(col_y):
    '''
    Calcule l'entropie d'un vecteur de classes y
    -----------params-----------
    col_y: représente une colonne entière mais aussi éventuellement un sous intervalle de cette colonne. 
    '''
    values,counts=np.unique(col_y, return_counts=True)
    #np.unique transforme les labels en proba il fait hyper rapidemment
    '''
    counts = []
    for c in classes:
        counts.append(np.sum(col_y == c))
    '''
    probs=counts/counts.sum()#pi
    return -np.sum(probs*np.log2(probs+1e-12))#formule H(Y)=-sum(pi*log2*pi)

def best_midpoint(x,y):
    '''
    Trouve le meilleur point milieu de split en utilisant la démarche en 7 étapes décrite par Alice Gao
    -----------params-----------
    x: est la colonne à discrétiser ou le sous intervalle considéré.
    y: est la colonne ou le sous intervalle de la classe (donc la colonne q2ui doit être déterminée).
    
    ->Retourne le meilleur gain informationelle calculé et le split point ou seuil de l'intervalle considéré.
    '''
    
    #1 Trier les instances de la feature continue
    values=np.sort(np.unique(x))
    if len(values)<2:
        return None,0

    H_before=entropy(y)#incertitude avant le splite
    best_gain=0
    best_seuil=None

    #points 2-5
    for i in range(len(values)-1):
        X=values[i]
        Y=values[i+1]
        #x==X ressort un tableau booléen avec True à chaque fois que la valeur de x est égal à X et False sinon.
        #y[x==X] retourne le tableau avec toutes les valeurs de y quand x vaut X
        #exemple concret:
        #Si x=np.array([1, 2, 2, 3]) et y=np.array([1,2,3,4]) et si X=2
        #alors x==X retourne array[(False,True,True,False)]
        #et y[x==X] ou dans ce cas y[x==2] retourne array([2,3])
        #C'est comme faire LX=np.array([y[i] for i in range(len(x)) if x[i] == X]) mais du coup moins efficace
        
        LX=y[x==X]#valeur de la classe y pour les index ou x=X
        LY=y[x==Y]#valeur de la classe y pour les index ou x=Y
        
        #point 6
        #note si LX=[0,0,0] alors set(LX)={0} et si LX=[0,1,0] alors set(LX)={0,1}
        if set(LX)==set(LY):#Les deux valeurs portent la même information de classe.
            continue
        
        seuil=(X+Y)/2#possible split point
        left=y[x<=seuil]#découpe des deux intervalles
        right=y[x>seuil]

        #point 7 but mesurer quelle est l'incertitude moyenne restante après le split.
        #Hafter = |left|/|y|*H(left) + |right|/|y|*H(right) formule de Fayad et Irani
        H_after=(len(left)/len(y))*entropy(left)+(len(right)/len(y))*entropy(right)
        gain=H_before-H_after

        if gain>best_gain:
            best_gain=gain
            best_seuil=seuil

    return best_seuil,best_gain

def find_all_thresholds(x,y,max_splits):#avec le Minimum Descrption Lenght MDL Fayyad et Irani 1993
    '''
    Gestion d'une pile d'intervalle pour effectuer les test de découpe midpoint récursivement
    Objectif:Trouver les seuils de discrétisation en utilisant midpoint et en utilisant une régularisation MDL
    On insère un critère de penalité pour que les petits gains ne produisent pas de split
    l'idée est de réduire la sous-catégorisation abusive.
    Si on met une pénalité de 0 la découpe est dirigée uniquement par max_splits et il y'aura autant de catégories.
    
	-> retourne une liste triée des seuils de découpe et donc une liste intervalle.
    '''

    tresholds=[]#liste des seuils
    intervals=[(x,y)]
    splits_done=0
    
    while intervals and splits_done < max_splits:
        #print(f"On entre dans la boucle->{max_splits} {splits_done < max_splits}")
        x_subpart,y_subpart=intervals.pop()
        seuil,gain=best_midpoint(x_subpart,y_subpart)

        #Seul un split apportant suffisament de gain d'information par rapport à la taille du sous intervalle est accepté.
        if seuil is None:
            continue

        #MDL soit Minimum Description Lenght Fayyad et Irani 1993
        #Le critère MDL acepte le seuil T si Gain(S,T)>log2(N-1)/N+delta(A,T;S)/N
        #avec delta(A,T;S)=log2(3^k-2)-(kH(S)-k1H(S1)-K2H(S2))
        #S est le sous ensemble de donnée qui est splité
        #K le nombre de classe dans S
        #k1,k2 les nombres de classes présentent dans S1 et S2 en gros interval droite et gauche
        #H est l'entropie de Shannon.
        N=len(y_subpart)
        if N<=1:
            continue

        k=len(np.unique(y_subpart))
        left=y_subpart[x_subpart<=seuil]#interval à gauche
        right=y_subpart[x_subpart>seuil]#interval à droite
        kL=len(np.unique(left))
        kR=len(np.unique(right))

        #delta(A,T;S) 1e-12 évite les log de 0
        delta=(np.log2(3**k-2)-(k*entropy(y_subpart)-kL*entropy(left)-kR*entropy(right)))
        penalty=np.log2(N-1+1e-12)/N+delta/N
        #Le split est accepté seulement si le gain est plus grand que la pénalité.
        #print(f"gain={gain},penalty={penalty}")

        #penalty=0 si on veut enlever la pénalité
        if gain<=penalty:
            continue
        #print(f"gain={gain},penalty={penalty}"))
        
        
        tresholds.append(seuil)
        splits_done+=1

        mask_left=x_subpart<=seuil
        mask_right=x_subpart>seuil

        intervals.append((x_subpart[mask_left], y_subpart[mask_left]))
        intervals.append((x_subpart[mask_right], y_subpart[mask_right]))
        #print(f"split {splits_done}: seuil={seuil}, gain={gain}")
    
    return sorted(tresholds)


def serial_supervised_discretizor(data_train,data_test,continuous_col_index_list,class_col,max_splits=5):
    '''
    Effectue la discrétization de toutes les colonnes continues du train et applique les intervalles calculés aux colonnes du test.
    -----------params-----------
    data_train et data_test: Le jeu de donnée train et test au format tableau numpy 2D.
    continuous_col_index_list:est une liste de booléens dans l'ordre des colonnes du train indiquant si continue=True.
    class_col: la colonne de la classe à déterminer.
    max_splits: le nombre de découpe maximum permis.

    ->retourne les jeu de données train et test discrétisé ainsi qu'un dictionnaire des paramètres utilisés.
    '''
    data_train_new=data_train.copy()
    data_test_new=data_test.copy()
    discretization_params={}#stockage des seuils par colonnes
    for col,is_continuous in enumerate(continuous_col_index_list):
        if not is_continuous:
            continue
            
        #calcul des seuils sur le train orignal
        x_train=data_train[:,col].astype(float)
        y_train=data_train[:,class_col]
        x_test=data_test[:,col].astype(float)
        tresholds=find_all_thresholds(x_train,y_train,max_splits)
        borders=[-np.inf]+tresholds+[np.inf]

        #application catégorie par features
        data_train_new[:,col]=(np.digitize(x_train,borders)-1)
        #data_test_new[:,col]=(np.digitize(data_test[:,col].astype(float),borders)-1)
        data_test_new[:, col]=np.digitize(x_test, borders)-1
        
        discretization_params[col]={"tresholds":tresholds,"nb_categories":len(borders)-1}
    
    '''    
    #vérification
    for col,is_continuous in enumerate(continuous_col_index_list):
        if is_continuous:
            print(f"col {col}",np.unique(data_train_new[:, col]),"nb catégories =", len(np.unique(data_train_new[:, col])))
    print(data_train_new[:15].astype(int))
    '''
    return data_train_new.astype(float),data_test_new.astype(float),discretization_params



if __name__ == "__main__":

    #Appel des fonctions.
    #--------------------------commun au deux méthodes---------------------------------
    #extraction des données
    datas_p=extract_pinguins_datas()[1]
    #print("Classe unique :", np.unique(datas_p[:, -1], return_counts=True))
    
    #print(datas_p[:1])
    #datas_p=np.roll(datas_p, shift=-1, axis=1)#inverse la position de la colonne 0 et la met à la fin.
    #print("-"*50)
    #print(datas_p[:1])

    #séparation en train et test
    data_train,data_test=define_train_test(datas_p)
    #retrait des valeurs manquantes
    data_train_clean,data_test_clean,continuous_col_index_list=manage_TRAIN_missing_values(data_train,data_test,10,"mean",42)
    #print("Classe unique :", np.unique(data_train_clean[:, -1], return_counts=True))
    #print("Classe unique :", np.unique(data_train_clean[:, 1], return_counts=True))
    #------------------------------------------------------------------------------------
    #print(continuous_col_index_list)

    '''
    print("--------Unsupervised------\n")
    #appel de la discrétisation par conteneurisation dite "binning"
    dict_list_cat_cut={0:[0,1,2,3],1:[0,1,2,3],2:[0,1,2,3],3:[0,1,2,3]}
    #le dictionnaire contient les listes de catégories que l'on veut appliquer pour séparer pour chaque colonne continue.
    dtrain_discretized_WQ,dtest_discretized_WQ,binning_paramsWQ=serial_binning_discretizor(data_train_clean,data_test_clean,continuous_col_index_list,dict_list_cat_cut,discretizor=discretize_equalwidth)
    dtrain_discretized_FQ,dtest_discretized_FQ,binning_paramsFQ=serial_binning_discretizor(data_train_clean,data_test_clean,continuous_col_index_list,dict_list_cat_cut,discretizor=discretize_equal_frequency)
    '''
    #values,counts=np.unique(dtrain_discretized_FQ[:,2], return_counts=True)
    #print(values)
    #print(binning_params)
    #plot_discretizationV1(data_train,dtrain_discretized,3,dict_list_cat_cut,1)
    #print(dtrain_discretized[:15])
    #print("-"*50)
    '''
    print("-----Train----")
    print(data_train_clean[:15].astype(int))
    print(dtrain_discretized[:15].astype(int))
    print(np.isnan(dtrain_discretized).sum(axis=0))
    print("-"*50)
    print("-----Test-----")
    print(data_test_clean[:15].astype(int))
    print(dtest_discretized[:15].astype(int))
    print(np.isnan(dtest_discretized).sum(axis=0))
    '''

    print("--------midpoint------\n")
    #appel de la discrétization dite supervisé du midpoint
    #print(data_test_clean[:30].astype(int))
    dtrain_discretized1,dtest_discretized1,discretization_params=serial_supervised_discretizor(data_train_clean,data_test_clean,continuous_col_index_list,class_col=-1,max_splits=3)
    #print(discretization_params)
    #dtrain_discretized1,dtest_discretized1,discretization_params=serial_supervised_discretizor(data_train_clean,data_test_clean,continuous_col_index_list,class_col=-1,max_splits=5)
    #dtrain_discretized2,dtest_discretized2,discretization_params=serial_supervised_discretizor(data_train_clean,data_test_clean,continuous_col_index_list,class_col=-1,max_splits=8)
    
    #check_analysis(dtrain_discretized1,dtest_discretized1,continuous_col_index_list,discretization_params)
    #print("-"*100)
    #check_analysis(dtrain_discretized2,dtest_discretized2,continuous_col_index_list,discretization_params)
    
    #print(dtrain_discretized1[:30].astype(int))
    #values,counts=np.unique(dtrain_discretized1[:,2], return_counts=True)
    #print(values)
    #print(discretization_params)
    #print(dtrain_discretized1[:15])
    #print("-"*50)
    '''
    print("-----Train----")
    print(data_train_clean[:15].astype(int))
    print(dtrain_discretized1[:15].astype(int))
    print(np.isnan(dtrain_discretized1).sum(axis=0))
    print("-"*50)
    print("-----Test-----")
    print(data_test_clean[:30].astype(int))
    print(dtest_discretized1[:30].astype(int))
    print(np.isnan(dtest_discretized1).sum(axis=0))
    '''
    #print(binning_paramsFQ)
    #print(discretization_params)


    #-> utiliser dtrain_discretized et dtest_discretized avec ID3








'''
#vieilles fonctions
def find_all_thresholds(x,y,max_splits=5,alpha=0.05):#version maison
    #gestion d'une pile d'intervall pour effectuer les test de découpe midpoint récursivement
    #Objectif:Trouver les seuils de discrétisation en utilisant midpoint et en utilisant une régularisation MDL
    #alpha: coeficient de pénalité entre 0.01 et 0.1  pour que les petits gains ne produisent pas de split
    #l'idée est de réduire la sous-catégorisation abusive.
    #Note si alpha est égal à 0 la découpe est dirigée uniquement par max_splits et il y'aura autant de catégories.
    
    tresholds=[]#liste des seuils
    intervals=[(x,y)]
    splits_done=0
    
    while intervals and splits_done < max_splits:
        x_subpart,y_subpart=intervals.pop()
        seuil,gain=best_midpoint(x_subpart,y_subpart)

        #calcul de la pénalité
        penalty=alpha*np.log2(len(y_subpart)) if len(y_subpart) > 0 else 0
        #Seul un split apportant suffisament de gain d'information par rapport à la taille du sous intervalle est accepté.
        
        #if seuil is None or gain<=0:
        if seuil is None or gain<=penalty:
            continue

        tresholds.append(seuil)
        splits_done+=1

        mask_left=x_subpart<=seuil
        mask_right=x_subpart>seuil

        intervals.append((x_subpart[mask_left], y_subpart[mask_left]))
        intervals.append((x_subpart[mask_right], y_subpart[mask_right]))
    
    return sorted(tresholds)

def manage_missing_values_old(data,missing_values="NA",numeric_strategy="mean",seed=42):
    """
    Remplace les valeurs manquantes NaN dans un numpy array
    Si numériques: par la moyenne ou la mediane
    Si catégoriques: par le mode avec un tirage aléatoire si égalité.
    retourne une liste des moyenne ou des fréquence
    """
    list_param_for_test=[]
    rng=np.random.default_rng(seed)
    data_new=data.copy()
    n_cols=data.shape[1]

    for i in range(n_cols):
        col=data_new[:,i]

        #colonne numérique? Sinon numpy ne peut pas tester les nan sur du text
        try:
            col_float=col.astype(float)
            mask=np.isnan(col_float)

            valide_vals = col_float[~mask]
            if len(valide_vals)==0:
                continue
            
            if numeric_strategy=="mean":
                fill_val=float(np.mean(valide_vals))
            elif numeric_strategy=="median":
                fill_val=float(np.median(valide_vals))
            else:
                raise ValueError("Votre stratégie doit être 'mean' ou 'median'.")
            
            list_param_for_test.append(fill_val)
            col[mask]=fill_val
            data_new[:, i]=col

        #sinon catégoriques
        except (ValueError, TypeError):
            mask=(col==missing_values)
            valide_vals=col[~mask]#prend l'inverse des colonnes sélectionnées par le mask ici les val non manquante
            #valide_vals=col[np.logical_not(mask)]
            if len(valide_vals)==0:
                continue

            values,counts=np.unique(valide_vals, return_counts=True)
            modes=values[counts==counts.max()]
            
            list_param_for_test.append(modes)
            fill_val=rng.choice(modes)

            col[mask]=fill_val
            data_new[:, i]=col
            

    return data_new,list_param_for_test
'''