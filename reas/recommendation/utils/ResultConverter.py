import copy

from src.PurchaseAnalytics.reas.recommendation.utils import Constants


def convert_FP_growth_result_format(resultWithReferenceCustomerAsDF):
    result_dict_list = resultWithReferenceCustomerAsDF.to_dict(orient='records')
    result = []
    for every_dictionary in result_dict_list:
        dict_copy = copy.deepcopy(every_dictionary)
        product = dict_copy["product"]
        items = dict_copy["items"]
        ref_customers = dict_copy["refCustomers"]
        longevity_list = dict_copy["longevityList"]
        result.append(convert_to_itemset_result_FPgrowth(product, items, ref_customers, longevity_list))
    return result


def convert_to_empty_result(product, items):
    return {"product": product,
            "item": items,
            "ref_customers": [[]],
            "longevity_list": [[]]}


def return_empty_data(resultWithReferenceCustomerAsDF):
    result = []
    # if resultWithReferenceCustomerAsDF is None:
    #     return result
    result_dict_list = resultWithReferenceCustomerAsDF.to_dict(orient='records')
    for every_dictionary in result_dict_list:
        dict_copy = copy.deepcopy(every_dictionary)
        product = dict_copy["product"]
        items = dict_copy["items"]
        result.append(convert_to_empty_result(product, items))
    return result


def convert_to_itemset_result_FPgrowth(product, items, users_list, longevity_list):
    unique_list = []
    for i in range(min(3, len(items))):
        temp = items[i]
        if product in temp:
            temp.remove(product)
        for value in temp:
            if value not in unique_list:
                unique_list.append(value)
                break

    new_users_list = []
    new_longevity_list = []

    for i in range(len(unique_list)):
        n_clusters = len(users_list[i])
        remaining_clusters = n_clusters
        curr_cluster = 0
        curr_length = 0

        inner_users_list = []
        inner_longevity_list = []
        empty_clusters = set()

        while len(inner_users_list) < 50 and remaining_clusters > 0:
            if curr_length < len(users_list[i][curr_cluster]):
                curr_customer = users_list[i][curr_cluster][curr_length]
                if curr_customer not in inner_users_list:
                    inner_users_list.append(curr_customer)
                    inner_longevity_list.append(longevity_list[i][curr_cluster][curr_length])
            else:
                empty_clusters.add(curr_cluster)
                if len(empty_clusters) == n_clusters:
                    break

            curr_cluster = (curr_cluster + 1) % n_clusters
            if curr_cluster == 0:
                curr_length += 1

        new_users_list.append(inner_users_list)
        new_longevity_list.append(inner_longevity_list)

    return {Constants.PRODUCT_COLUMN: product,
            Constants.MODIFIEDPREFIXSPAN_PRODUCT_COLUMN: unique_list,
            Constants.REFERENCE_COLUMN: new_users_list,
            Constants.LONGEVITY_LIST_COLUMN: new_longevity_list}


def convert_next_buy_result_format(result):
    result_dict_list = result.to_dict(orient='records')
    print("result_dict_list", result_dict_list)
    result = []
    for every_dictionary in result_dict_list:
        dict_copy = copy.deepcopy(every_dictionary)
        pattern = dict_copy["pattern"]
        usersList = dict_copy["usersList"]
        longevity_list = dict_copy["longevityList"]
        result.append(convert_to_itemset_result(pattern, usersList, longevity_list))
    return result


def convert_to_itemset_result(pattern, user_List, longevity_list):
    usersList = []
    longevityList = []
    emptyClusters = set()

    n_Clusters = len(user_List)
    remainingClusters = n_Clusters
    currCluster = 0
    currLength = 0

    while len(usersList) < 50 and remainingClusters > 0:
        if currLength < len(user_List[currCluster]):
            curr_user = user_List[currCluster][currLength]
            if curr_user not in usersList:
                usersList.append(curr_user)
                longevityList.append(longevity_list[currCluster][currLength])
        else:
            emptyClusters.add(currCluster)
            if len(emptyClusters) == n_Clusters:
                break

        currCluster = (currCluster + 1) % n_Clusters
        if currCluster == 0:
            currLength += 1

    return {
        Constants.PATTERN_COLUMN: list(pattern),
        Constants.USER_LIST_COLUMN: usersList,
        Constants.LONGEVITY_LIST_COLUMN: longevityList
    }


def convert_to_empty_itemset_result(pattern):
    return {"pattern": list(pattern),
            "usersList": [],
            "longevityList": []}


def return_next_buy_empty_data(resultWithReferenceCustomerAsDF):
    result_dict_list = resultWithReferenceCustomerAsDF.to_dict(orient='records')
    result = []
    for every_dictionary in result_dict_list:
        dict_copy = copy.deepcopy(every_dictionary)
        pattern = dict_copy["pattern"]
        result.append(convert_to_empty_itemset_result(pattern))
    return result

