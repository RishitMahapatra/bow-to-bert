
def f1_for_label(y_true, y_pred, label):
    '''
    We will calculate f1 score for the labels using this formula:
    f1 = ( 2 X TP )/( 2 X TP + FP + FN)
    '''
    tp = 0 #true positives
    fp = 0 #false positives
    fn = 0 #false negatives 
    for t, p in zip(y_true, y_pred):
        if t == label and p == label : #true positive condition
            tp+=1 
        if t == label and p!=label: #false negative condition
            fn +=1
        if t != label and p == label : #false positive condition
            fp +=1 
    denom =  2 * tp + fp+fn
    if denom==0:
        return 0.0
    else:
        return (2 * tp )/ denom 

'''
#check f1 block
if __name__ == "__main__":
    gold = ["SUPPORTS", "SUPPORTS", "REFUTES", "NEI", "NEI", "NEI"]
    pred = ["SUPPORTS", "REFUTES", "REFUTES", "NEI", "NEI", "SUPPORTS"]
    print(f1_for_label(gold, pred, "SUPPORTS")) 
'''

LABELS = ("SUPPORTS", "REFUTES", "NEI")

def macro_f1(y_true, y_pred, labels=LABELS):
    """
    In this function, Macro means the plain average of the three F1s. 
    Every label counts equally, even one the model never predicts (its F1 is 0 and drags the average down). 
    That is why it's a stricter metric than accuracy.
    """
    #converting the generators to iterables by converting to list 
    y_true = list(y_true) 
    y_pred = list(y_pred)
    if len(y_pred) !=len(y_true) : #mismatch length 
        raise ValueError("Mismatched length of y_pred and y_true list. Both must have same length")
    
    #creating dictionary with keys being the labels and values being the corresponding f1_Score
    label_f1_score = {}
    for label in labels:
        label_f1_score[label] = f1_for_label(y_true = y_true, y_pred=y_pred, label  = label)
    
    macro = sum(label_f1_score.values()) / len(labels)
    return macro, label_f1_score

'''# testing macro_f1 function
if __name__ == "__main__":
    gold = ["SUPPORTS", "SUPPORTS", "REFUTES", "NEI", "NEI", "NEI"]
    pred = ["SUPPORTS", "REFUTES", "REFUTES", "NEI", "NEI", "SUPPORTS"]
    print(macro_f1(gold, pred))
    print(macro_f1(["SUPPORTS", "REFUTES", "NEI"], ["SUPPORTS"] * 3))
'''

#calculating accuracy 
def accuracy(y_true, y_pred):
    """
    Calculating the accuracy. It is the fraction of labels equal to goal label. 
    We will use the formula: TP/ Total 
    """
    tp = 0 #true positives 
    for true_val, predicted_val in zip (y_true , y_pred):
        if true_val == predicted_val: #when both are having the same labels -> correct prediction
            tp+=1 
    #end of loop
    accuracy_score = tp / len(y_true)
    return accuracy_score

'''#testing accuracy score function
if __name__ == "__main__":
    gold = ["SUPPORTS", "SUPPORTS", "REFUTES", "NEI", "NEI", "NEI"]
    pred = ["SUPPORTS", "REFUTES", "REFUTES", "NEI", "NEI", "SUPPORTS"]
    print(macro_f1(gold, pred))
    print(macro_f1(["SUPPORTS", "REFUTES", "NEI"], ["SUPPORTS"] * 3))
    print ("accuracy_score=", accuracy(gold, pred))
'''

#building the function for confusion matrix 
def confusion_matrix (y_true, y_pred, labels = LABELS):
    """Counts of (gold, predicted) pairs. Rows = gold label, columns = predicted label."""
    matrix = []
    for gold_label in labels:
        row = []
        for pred_label in labels:
            count = 0
            for t, p in zip(y_true, y_pred):
                if t == gold_label and p == pred_label:
                    count += 1
            row.append(count)
        matrix.append(row)
    return matrix 
#testing accuracy score function
if __name__ == "__main__":
    gold = ["SUPPORTS", "SUPPORTS", "REFUTES", "NEI", "NEI", "NEI"]
    pred = ["SUPPORTS", "REFUTES", "REFUTES", "NEI", "NEI", "SUPPORTS"]
    print(macro_f1(gold, pred))
    print(macro_f1(["SUPPORTS", "REFUTES", "NEI"], ["SUPPORTS"] * 3))
    print ("accuracy_score=", accuracy(gold, pred))
    for row in confusion_matrix(gold, pred):
        print(row)
        
