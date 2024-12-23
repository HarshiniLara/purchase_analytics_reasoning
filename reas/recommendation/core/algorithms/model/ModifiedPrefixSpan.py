def rmLowSup(D, Cx, postfixDic, minSup):
    '''
    Delete the candidate set with low support according to the current candidate set
    '''
    Lx = Cx
    for iset in Cx.copy():
        if len(postfixDic[iset]) / len(D) < minSup:
            Lx.remove(iset)
            postfixDic.pop(iset)

    return Lx, postfixDic


def createC1(D, minSup):
    '''Generate the first candidate sequence, the set sequence of length 1

    '''
    C1 = []
    postfixDic = {}  # The starting position of each sequence corresponding to the set, {(1,):{0:2,3:1}} indicates that the prefix (1,) is 2 at the end of the 0 sequence, and the end of the 3 sequence is 1
    lenD = len(D)
    for i in range(lenD):
        for idx, item in enumerate(D[i]):
            if tuple([item]) not in C1:
                postfixDic[tuple([item])] = {}
                C1.append(tuple([item]))
            if i not in postfixDic[tuple([item])].keys():
                postfixDic[tuple([item])][i] = idx
    L1, postfixDic = rmLowSup(D, C1, postfixDic, minSup)

    return L1, postfixDic


def genNewPostfixDic(D, Lk, prePost):
    '''Generate the corresponding PrefixSpan suffix based on the candidate set

    parameter:
        D：data set
        Lk: selected set
        prePost: the suffix of the previous prefix set

    Based on assumptions:
        The suffix of (1,2) can only appear in the suffix list of (1,)
    e.g.
       postifixDic[(1,2)]={1:2,2:3} prefix (1,2) is 2 at the end of the first line and 3 at the end of the second line
    '''
    postfixDic = {}
    for Ck in Lk:
        # The suffix of (1,2) can only appear in the suffix list of (1,)
        postfixDic[Ck] = {}
        tgt = Ck[-1]
        prePostList = prePost[Ck[:-1]]
        for r_i in prePostList.keys():
            for c_i in range(prePostList[r_i] + 1, len(D[r_i])):
                if D[r_i][c_i] == tgt:
                    postfixDic[Ck][r_i] = c_i
                    break
    return postfixDic


def psGen(D, Lk, postfixDic, minSup, minConf):
    '''Generate a new set of candidates of length + 1
    '''

    retList = []
    lenD = len(D)
    # visit every prefix
    for Ck in Lk:
        item_count = {}  # Count how many lines of suffix items appear in the suffix
        # access each line where the prefix appears
        for i in postfixDic[Ck].keys():
            # Access each character starting from the prefix
            item_exsit = {}
            for j in range(postfixDic[Ck][i] + 1, postfixDic[Ck][i] + 2):
                if j < len(D[i]):
                    if D[i][j] not in item_count.keys():
                        item_count[D[i][j]] = 0
                    if D[i][j] not in item_exsit:
                        item_count[D[i][j]] += 1
                        item_exsit[D[i][j]] = True


        c_items = []

        # Filter candidate characters based on minSup and minConf
        for item in item_count.keys():
            if item_count[item] / lenD >= minSup and item_count[item] / len(postfixDic[Ck]) >= minConf:
                c_items.append(item)

        # Combine the filtered characters into new candidates and add them to the candidate set
        for c_item in c_items:
            retList.append(Ck + tuple([c_item]))

    return retList


def PrefixSpan(D, minSup=0.5, minConf=0.5, sptNum=False):
    L1, postfixDic = createC1(D, minSup)
    Dic_L1 = [{x: len(postfixDic[x])} for x in L1]
    Dic_L = [Dic_L1]
    L = [L1]
    k = 2
    while len(L[k - 2]) > 0:
        # Generate a new candidate set
        Lk = psGen(D, L[k - 2], postfixDic, minSup, minConf)
        # Get a new suffix based on the new candidate set
        postfixDic = genNewPostfixDic(D, Lk, postfixDic)
        Dic_Lk = [{x: len(postfixDic[x])} for x in Lk]
        # add to the collection
        L.append(Lk)
        Dic_L1.append(Dic_Lk)
        k += 1

    return Dic_L


