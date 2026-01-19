import numpy as np

def extract_pinguins_datas():
    """
    Author : Milo

    Load the Pinguin's CSV and convert categorials's columns into numerical values (species, islands, sex) according to predined rules. Replace "NA" values by np.nan and return two numpy array : header and data
    """
    filename = "palmer_penguins.csv"

    with open(filename, "r", encoding="utf-8") as f:
        header_line = f.readline().strip()

    header = []
    for h in header_line.split(",") :
        header.append(h.strip().strip('"'))

    species_rules = {"Adelie": 0., "Gentoo": 1., "Chinstrap": 2.}
    islands_rules = {"Torgersen": 0., "Biscoe": 1., "Dream": 2.}
    sex_rules = {"male": 0., "female": 1.}

    def clean(x):
        if isinstance(x, bytes):
            x = x.decode("utf-8")   # (bytes) b'"..."' -> (string) "..."
        return x.strip().strip('"') # retire les espaces et tabulations, puis guillments supplémentaire

    def conv_species(x):
        x = clean(x)
        if x == "NA" :
            return np.nan
        return species_rules[x]

    def conv_island(x):
        x = clean(x)
        if x == "NA" :
            return np.nan
        return islands_rules[x]

    def conv_sex(x):
        x = clean(x)
        if x == "NA" :
            return np.nan
        return sex_rules[x]

    datas = np.genfromtxt(
        filename,
        delimiter=',',
        skip_header=1,
        converters={
            0: conv_species,
            1: conv_island,
            6: conv_sex
        },
        missing_values=["NA"],
        filling_values=np.nan
    )


    datas[:, [0, -1]] = datas[:, [-1, 0]]           # permet d'avoir le label sur la dernière colonne
    header[0], header[-1] = header[-1], header[0]   # comme dans le jeu de données thyroide

    return header, datas

def extract_thyroid_datas():
    """
    Author : Milo
    
    Load the thyroid's cancer CSV et convert the categorials columns into numerical values according to predifined rules. Replace "NA" by np.nan and return two numpy array : header and datas\n
    """

    filename = "differentiated_thyroid_cancer_recurrence.csv"

    with open(filename, "r", encoding="utf-8") as f:
        header_line = f.readline().strip()

    header = []
    for h in header_line.split(",") :
        header.append(h.strip().strip('"'))

    gender_rules = {"M": 0., "F": 1.}
    yes_no_rules = {"No": 0., "Yes": 1.}
    thyroid_function_rules = {"Euthyroid": 0, "Clinical Hyperthyroidism": 1, "Clinical Hypothyroidism": 2, "Subclinical Hyperthyroidism":3,"Subclinical Hypothyroidism":4}
    examination_rules = {"Single nodular goiter-left":0, "Single nodular goiter-right":1, "Multinodular goiter":2, "Diffuse goiter":3, "Normal":4}
    adenopathy_rules = {"No":0, "Left":1, "Right":2, "Extensive":3, "Bilateral":4, "Posterior":5}
    pathology_rules = {"Micropapillary":0, "Papillary":1, "Follicular":2, "Hurthel cell":3}
    focality_rules = {"Uni-Focal":0, "Multi-Focal":1}
    risk_rules = {"Low":0, "Intermediate":1, "High":2}
    T_rules = {"T1a":0,"T1b":1,"T2":2,"T3a":3,"T3b":4,"T4a":5,"T4b":6}
    N_rules = {"N0":0, "N1a":1, "N1b":2}
    M_rules = {"M0":0, "M1":1}
    stage_rules = {"I":0, "II":1, "III":2, "IVA":3, "IVB":4}
    response_rules = {"Indeterminate":0, "Excellent":1, "Structural Incomplete":2, "Biochemical Incomplete":3}
 
    def conv_gender(x):
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return gender_rules[x]

    def conv_yes_no(x):
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return yes_no_rules[x]

    def conv_thyroid_function(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return thyroid_function_rules[x]    

    def conv_examination(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return examination_rules[x]

    def conv_adenopathy(x):
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" : 
            return np.nan
        return adenopathy_rules[x]

    def conv_pathology(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return pathology_rules[x]   

    def conv_focality(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return focality_rules[x]    

    def conv_risk(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return risk_rules[x]    

    def conv_T(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return T_rules[x]

    def conv_N(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return N_rules[x]

    def conv_M(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return M_rules[x]

    def conv_stage(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return stage_rules[x]

    def conv_response(x): 
        if isinstance(x, bytes):
            x = x.decode("utf-8")
        if x == "NA" :
            return np.nan
        return response_rules[x]

    datas = np.genfromtxt(
        filename,
        delimiter=',',
        skip_header=1,

        converters={
            1: conv_gender,
            2: conv_yes_no,
            3: conv_yes_no,
            4: conv_yes_no,
            5: conv_thyroid_function,
            6: conv_examination,
            7: conv_adenopathy,
            8: conv_pathology,
            9: conv_focality,
            10: conv_risk,
            11: conv_T,
            12: conv_N,
            13: conv_M,
            14: conv_stage,
            15: conv_response,
            16: conv_yes_no
        },
        missing_values=["NA"],  # nécessaire pour les colonnes où les règles ne sont pas spécifiée
        filling_values=np.nan
    )

    return header, datas

# header_p, datas_p = extract_pinguins_datas()
# header_t, datas_t = extract_thyroid_datas()