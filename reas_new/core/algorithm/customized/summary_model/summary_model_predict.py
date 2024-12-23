from summary_input import SummaryInput
import requests
import json
import re

def post_process_fb_summary(summary: str, summary_inp: dict):
    product_id = summary_inp.get('reas_product_id')
    user_id = summary_inp.get('reas_user_id')
    reference_customers = summary_inp.get('reference_customers', [])
    matching_attributes = summary_inp.get('matching_attributes', [])
    
    processed_keys = set()
    processed_values = set()
    
    if product_id:
        summary = re.sub(f"\\b{product_id}\\b", f"<<what/record_id/{product_id}>>", summary)
    if user_id:
        summary = re.sub(f"\\b{user_id}\\b", f"<<whom/record_id/{user_id}>>", summary)
    for customer_id in set(reference_customers):
        summary = re.sub(f"\\b{customer_id}\\b", f"<<whom/record_id/{customer_id}>>", summary)
    
    for attr in matching_attributes:
        for key, value in attr.items():
            if value not in processed_values:
                summary = re.sub(f"\\b{value}\\b", f"<<whom/field_label/field_value/{value}>>", summary)
                processed_values.add(value)
            if key not in processed_keys:
                summary = re.sub(f"\\b{key}\\b", f"<<whom/field_label/{key}>>", summary)
                processed_keys.add(key)
    
    return summary

def post_process_rebuy_summary(summary: str, prompt_input: dict):
    user_id = prompt_input.get('user')
    recommended_product = prompt_input.get('recommended_product')

    if user_id:
        summary = re.sub(f"\\b{user_id}\\b", f"<<whom/record_id/{user_id}>>", summary)
    if recommended_product:
        summary = re.sub(f"\\b{recommended_product}\\b", f"<<what/record_id/{recommended_product}>>", summary)

    return summary

def post_process_summary(summary, user_id, recommended_product, last_purchased_product):
    products = [recommended_product, last_purchased_product]
    for product in set(products):
        if product:
            summary = re.sub(f"\\b{product}\\b", f"<<what/record_id/{product}>>", summary)
    if user_id:
        summary = re.sub(f"\\b{user_id}\\b", f"<<whom/record_id/{user_id}>>", summary)
    return summary

def finalize_summary(summary_text, user_id, recommended_product):
    types = []
    values = []

    pattern = re.compile(r"<<(.*?)>>")
    matches = pattern.findall(summary_text)

    unique_mapping = {}
    index = 0
    for match in matches:
        parts = match.split('/')
        if len(parts) == 3:
            type_tag = f"{parts[0]}/{parts[1]}"
            value = parts[2]
            if value not in unique_mapping:
                unique_mapping[value] = index
                types.append(type_tag)
                values.append(value)
                index += 1

    for match in matches:
        parts = match.split('/')
        if len(parts) == 3:
            value = parts[2]
            idx = unique_mapping.get(value)
            if idx is not None:
                summary_text = summary_text.replace(f"<<{match}>>", f"{{{idx}}}", 1)

    output = {
        'user_id': user_id,
        'recommended_product': recommended_product,
        'summary': {
            'text': summary_text,
            'types': types,
            'values': values
        },
        'message': 'success'
    }

    return output


def finalize_summary_FB(summary_text, user_id, recommended_product):
    types = []
    values = []

    pattern = re.compile(r"<<(.*?)>>")
    matches = pattern.findall(summary_text)

    unique_mapping = {}
    index = 0
    for match in matches:
        parts = match.split('/')
        if len(parts) == 3:
            type_tag = f"{parts[0]}/{parts[1]}"
            value = parts[2]
            if value not in unique_mapping:
                unique_mapping[value] = index
                types.append(type_tag)
                values.append(value)
                index += 1
        elif len(parts) == 4:
            type_tag = f"{parts[0]}/{parts[1]}/{parts[2]}"
            value = parts[3]
            if value not in unique_mapping:
                unique_mapping[value] = index
                types.append(type_tag)
                values.append(value)
                index += 1

    for match in matches:
        parts = match.split('/')
        if len(parts) == 3:
            value = parts[2]
            idx = unique_mapping.get(value)
            if idx is not None:
                summary_text = summary_text.replace(f"<<{match}>>", f"{{{idx}}}", 1)
        elif len(parts) == 4:
            value = parts[3]
            idx = unique_mapping.get(value)
            if idx is not None:
                summary_text = summary_text.replace(f"<<{match}>>", f"{{{idx}}}", 1)

    output = {
        'user_id': user_id,
        'recommended_product': recommended_product,
        'summary': {
            'text': summary_text,
            'types': types,
            'values': values
        },
        'message': 'success'
    }

    return output

class SummaryModelPredict:
    def __llm_request(self, data):
        url = "http://crmdi-gpu4:5000/gpu/llm/text/api/llm_generation/generate"
        prompt = f"<INST><s>{data}</INST>"
        payload = json.dumps({
            "prompt": prompt,
            "max_tokens": 1500,
            "temperature": 0.1
        })
        headers = {
            'Content-Type': 'application/json',
            'signature': 'OMGXFyWnG/9ftNG+UKkpaCYmqHM6HMuPTyHeFyFgtlATdBji4SvzExcFd/3U1iWJZXcIH7dQ1RmvO50myp7u69Be7rNY27BZNmonBxQxxYQrbzRxM5G2g4queh4GoYTUNDOARp+TFbUFSY4uVuKqWvvSBCKh5sZJQI5kmGkyAAYo00nxwcoXZYOk9sNVpLwkUnT8OdjWtWIWGGNYLcIjHkWfL8hn9KR3yu7g8CVhoi4C2pKM3WeVbc44+OKdePJunHbmuPZ/W0cf6ksR1i/VVDQzBgLaiUGohp4yA4iFDneg2I4+4BMaEcWUlcToqpBjeGKgIOGLk0R9rRjOYuuctg==-1710142016958'
        }

        response = requests.request("POST", url, headers=headers, data=payload)
        result = response.json()

        data = result['text'][0]

        return data

    def frequently_bought_together_prompt(self, json_for_summary, recommended_product, last_purchased_product,
                                          is_pixie=False):

        if is_pixie:
            prompt = f"""
                            Given below are the descriptions of keys of an input json derived for a user and their recommended product and the actual input json. Based on you understanding of the json schema, generate a short summary on the input json in professional manner. 

                            Sample Input:{{"last_purchased_product": "Product_2", "recommended_product": "Product_1","category_type": "Frequently bought together", "percent": 78, "purchase_probability":90, "module":{{"what_module": "room",  "whom_module": "guest", "linking_module": "bookings"}}}}

                            Sample Summary: Based on the guest's recent booking of Product_2, we recommend Product_1 as it is frequently booked together with it, with a percentage of 78% of bundled bookings involving both rooms. The booking probability for the guest to be interested in Product_1 is 90%.

                            Sample Input:{{"last_purchased_product": "Product_2","recommended_product": "Product_1","category_type": "Frequently bought together", "percent": 70, "purchase_probability":15, "module":{{"what_module": "product",  "whom_module": "contact", "linking_module": "deals"}}}}

                            Sample Summary: Based on the contact's recent deal involving Product_2, we recommend Product_1 as it is frequently bundled with Product_2, with 70% of deals involving both products. The probability of a successful deal for Product_1 with this contact is estimated to be only 15%.
                            
                            Instructions:

                            1. category_type: "Frequently bought together " Recommended product is frequently {{json_for_summary['modules']['linking_module']}} together with the product the user recently purchased within a span of 1 Day. 
                            2. percent : percent of bundled transaction of "Bought Product" involving "Recommended product"
                            3. purchase_probability: State the likelihood (in percentage) that the user will be interested in the recommended product based on past behavior.
                            4. recommended_product: product to be recommended to the user.
                            5. last_purchased_product: last purchased product of the user.
                            6. module: what_module (what kind of offering), whom_module (to whom it is given), linking_module (context/dataset linking what and whom)

                            Strictly generate only the summary.
                            Don't use the word "purchase" or "transaction" unnecessarily, understand the context with the help of the modules and generate the summary accordingly.
                            If the modules are not meaningful or do not significantly impact the context, ensure the summary is generalized and omit mentioning the the context and the module names.

                            Input: {json_for_summary}

                            Summary: Based on the input JSON and the modules provided, generate a professional summary that can be interpreted easily. Understand the context with the help of the relationship between the recipient (whom module) and the offering (what module), and how the context (linking module) influences this relationship. The summary should be specific, meaningful, and personalized, leveraging the given context and input JSON effectively.

                                                """
            summary_text = self.__llm_request(prompt)
            validation = self.validate_llm_output(summary_text, ['Product_1', 'Product_2'])
            if validation:
                summary_text = self.__product_pattern(recommended_product, last_purchased_product, summary_text)
            else:
                purchase_probability = json_for_summary.get('purchase_probability', 0)
                isLow = ""
                if purchase_probability<=20:
                    isLow = "only"
                summary_text = f"""Based on recent activities involving {last_purchased_product}, we recommend {recommended_product} as it is frequently associated with it, with a percentage of {json_for_summary.get('percent', 0)}% of activities involve both. The likelihood for the user to be interested in {recommended_product} is {isLow} {purchase_probability}%, based on past behavior."""

        else:

            prompt = f"""
            Given below are the descriptions of keys of an input json derived for a user and their recommended product and the actual input json. Based on you understanding of the json schema, generate a short summary on the input json in professional manner. 


            Sample Input:{{"last_purchased_product": "Product_2", "recommended_product": "Product_1","category_type": "Frequently bought together", "count": 30, "percent": 78, "purchase_probability":90, "module":{{"what_module": "room",  "whom_module": "guest", "linking_module": "bookings"}}}}

            Sample Summary: Based on the guest's recent booking of Product_2, we recommend Product_1. These rooms have been booked together 30 times in historical bookings, with 78% of combined bookings including both rooms. The probability of the guest being interested in Product_1 is estimated to be 90%
            
            Sample Input:{{"last_purchased_product": "Product_2", "recommended_product": "Product_1", "category_type": "Frequently bought together", "count": 30, "percent": 86, "purchase_probability":80, "module":{{"what_module": "product",  "whom_module": "contact", "linking_module": "deals"}}}}

            Sample Summary: Based on the contact's recent deal involving Product_2, we recommend Product_1. These products have been dealt together 30 times in historical deals, with 86% of combined deals including both products. The probability of the contact being interested in Product_1 is estimated to be 80%.
            
            Sample Input:{{"last_purchased_product": "Product_2", "recommended_product": "Product_1", "category_type": "Frequently bought together", "count": 30, "percent": 86, "purchase_probability":80, "module":{{"what_module": "module1",  "whom_module": "none", "linking_module": "null"}}}}

            Sample SUmmary: Based on the user's recent interaction with Product_2, we recommend Product_1. These items have been selected together 30 times in historical data, with 86% of combined selections including both items. The probability of the user being interested in Product_1 is estimated to be 80%            
            
            Instructions:

            1. category_type: "Frequently bought together " Recommended product is frequently {{json_for_summary['modules']['linking_module']}} together with the product the user recently purchased within a span of 1 Day. Include the frequency of how often these products are bought together.
            2. percent : percent of bundled transaction of "Bought Product" involving "Recommended product"
            3. purchase_probability: State the likelihood (in percentage) that the user will be interested in the recommended product based on past behavior.
            4. count: Co-purchased count of recommended product and last purchased product
            5. recommended_product: product to be recommended to the user.
            6. last_purchased_product: last purchased product of the user.
            7. module: what_module (what kind of offering), whom_module (to whom it is given), linking_module (context/dataset linking what and whom)

            Strictly generate only the summary
            Don't use the word "purchase" unnecessarily, understand the context with the help of the modules and generate the summary accordingly.
            Instead of using "transaction" use relevant word related to the modules.

            If the modules are not meaningful or do not significantly impact the context, ensure the summary is generalized and does not mention the module names: Sample input: {{"modules": "what_module": "module1", "whom_module": "xxx", "linking_module": "module3"}}, Sample summary: ased on the user's recent interaction with <<what/Standard room>>, we recommend <<what/Suite room>>. These choices have been co-selected 3 times in historical data, with 40% of combined selections including both items. The probability of the user being interested in <<what/Suite room>> is estimated to be 80%.
            If the input probability is 1, it is 1%.


            Input: {json_for_summary}

            Summary: Based on the provided input and implicit reference to the modules,
                                        """
            summary_text = self.__llm_request(prompt)
            validation = self.validate_llm_output(summary_text, ['Product_1', 'Product_2'])
            if validation:
                summary_text = self.__product_pattern(recommended_product, last_purchased_product, summary_text)
            else:
                purchase_probability = json_for_summary.get("purchase_probability", 0)
                isLow = ""
                if purchase_probability<=20:
                    isLow = "only"
                summary_text = f"""Based on recent activities involving {last_purchased_product}, we recommend {recommended_product}. These have been associated together {json_for_summary.get('count', 0)} times in historical activities, with {json_for_summary.get('percent', 0)}% of bundled activities involving both of them. The probability of the user being interested in {recommended_product} is {isLow} {purchase_probability}%, based on past behavior."""

        return summary_text
    def customer_who_bought_also_bought_prompt(self, recommended_product, last_purchased_product, json_for_summary,
                                               is_pixie=False):

        if is_pixie:
            prompt = f""" Given below are the descriptions of keys of an input json derived for a user and their recommended product and the actual input json. Based on you understanding of the json schema, generate a short summary on the input json in professional manner. 


                            Sample Input:{{ "last_purchased_product": "Product_2", "recommended_product": "Product_1",
                                            "category_type": "Customer Who Bought Also Bought", 
                                            "percent": 78, "purchase_probability":90,
                                            "module": {{ "what_module": "room",  "whom_module": "guest", "linking_module": "bookings" }} }}

                            Sample Summary: Based on the guest's recent booking history, we recommend Product_1 as it is frequently co-booked with Product_2, which was the last room booked by the guest. Approximately 78% of bookings involving Product_1 include a booking for Product_2. The booking probability for this guest, based on their past behavior, is estimated to be 90%.

                            Sample Input:{{ "last_purchased_product": "Product_2", "recommended_product": "Product_1", 
                                            "category_type": "Customer Who Bought Also Bought", 
                                            "percent": 69, "purchase_probability":10,
                                            "module": {{ "what_module": "food", "whom_module": "customer",  "linking_module": "orders"}}}}

                            Sample Summary: Based on the customer's recent order history, we recommend Product_1 as it is frequently co-ordered with Product_2, which was the last item ordered by the customer. Approximately 69% of orders involving Product_1 include an order for Product_2. The ordering probability for this customer, based on their past behavior, is estimated to be only 10%.
                            
                            Instructions:

                            1. recommended_product: product to be recommended to the user.
                            2. last_purchased_product: last purchased product of the user.
                            3. percent : percent of co-purchased transactions of "Bought Product" involving 
                            "Recommended product"
                            4. purchase_probability: State the likelihood (in percentage) that the user will be 
                            interested in the recommended product based on past behavior.
                            5. category_type: "Customer Who Bought Also Bought" It is a bought alongside with 
                            the product the user has already purchased. Include the count of how many people who 
                            bought "bought product" also bought "Recommended product".
                            6. module: what_module (what kind of offering), whom_module (to whom it is given), linking_module (context/dataset linking what and whom)

                            Don't use "frequently bought together" in summary. Strictly generate only the summary
                            Don't use the word "purchase" unnecessarily, understand the context with the help of the modules and generate the summary.
                            Strictly include both the percent field and the purchase_probability field from json_for_summary and don't mention the category_type.

                            If the modules are not meaningful or do not significantly impact the context, ensure the summary is generalized and does not mention the module names.
                            Stick to the sample summary format.
                            
                            Input: {json_for_summary}

                            Summary: Based on the provided input and how can the modules be used for summary generation,
                            """
            summary_text = self.__llm_request(prompt)
            validation = self.validate_llm_output(summary_text, ['Product_1', 'Product_2'])
            if validation:
                summary_text = self.__product_pattern(recommended_product, last_purchased_product, summary_text)
            else:
                purchase_probability = json_for_summary.get('purchase_probability', 0)
                isLow = ""
                if purchase_probability<=20:
                    isLow = "only"
                summary_text = f"""Based on recent activities, we recommend {recommended_product} as it is mostly co-involved with {last_purchased_product}, which was the last one bought by the user. Approximately {json_for_summary.get("percent", 0)}% of activities involving {recommended_product} also include {last_purchased_product}. The likelihood for this user to be interested in {recommended_product}, based on their past behavior, is estimated to be {isLow} {purchase_probability}%."""
        else:

            prompt = f""" Given below are the descriptions of keys of an input json derived for a user and their recommended product and the actual input json. Based on you understanding of the json schema, generate a short and simple summary on the input json in professional manner. 

                        Sample Input:{{"last_purchased_product": "Product_2", "recommended_product": "Product_1",
                                        "category_type": "Customer Who Bought Also Bought", 
                                        "count": 30, "percent": 78, "purchase_probability":90,
                                        "module": {{ "what_module": "room", "whom_module": "guest", "linking_module": "bookings" }}}}

                        Sample Summary: Based on our analysis of the guest's booking history, we recommend Product_1 because it is frequently co-booked with Product_2, which was recently booked by the guest. These rooms have been co-booked 30 times in historical bookings, with approximately 78% of bookings involving Product_1 also including a booking for Product_2. The booking probability for this guest, based on their past booking behavior, is estimated to be 90%.
                        
                        Sample Input:{{ "last_purchased_product": "Product_2", "recommended_product": "Product_1", 
                                        "category_type": "Customer Who Bought Also Bought", 
                                        "count": 50, "percent": 69, "purchase_probability":80,
                                        "module": {{ "what_module": "product", 
                                                        "whom_module": "contact", 
                                                        "linking_module": "deals" 
                                                        }}}}

                        Sample Summary:  Based on our analysis of the contact's deal history, we recommend Product_1 as it is frequently co-dealt with Product_2, which was recently dealt by the contact. These products have been co-dealt 50 times in historical deals, with approximately 69% of deals involving Product_1 also including a deal for Product_2. The deal success probability for this contact, based on their past deal behavior, is estimated to be 80%.

                        Instructions:

                        1. recommended_product: product to be recommended to the user.
                        2. last_purchased_product: last purchased product of the user.
                        3. count: Co-purchased count of recommened product and last purchased product
                        4. category_type: "Customer Who Bought Also Bought" It is a bought alongside 
                        with the product the user has already purchased. Include the count of how many 
                        people who bought "bought product" also bought "Recommended product".
                        5. percent : percent of co-purchased transactions of "Bought Product" involving 
                        "Recommended product"
                        6. purchase_probability: State the likelihood (in percentage) that the user will 
                        be interested in the recommended product based on past behavior.
                        7. module: what_module (what kind of offering), whom_module (to whom it is given), linking_module (context/dataset linking what and whom)

                        Don't use "frequently bought together" in summary. Strictly generate only the summary.
                        Don't use the word "purchase" unnecessarily, understand the context with the help of the modules and generate the summary.

                        If the modules are not meaningful or do not significantly impact the context, ensure the summary is generalized and does not mention the module names.
                        Stick to the sample summary format.

                        Input: {json_for_summary}

                        Summary: Based on the provided input and implicit reference to the modules,
                        """
            summary_text = self.__llm_request(prompt)
            validation = self.validate_llm_output(summary_text, ['Product_1', 'Product_2'])
            if validation:
                summary_text = self.__product_pattern(recommended_product, last_purchased_product, summary_text)
            else:
                purchase_probability = json_for_summary.get('purchase_probability', 0)
                isLow = ""
                if purchase_probability<=20:
                    isLow = "only"
                summary_text = f"""Based on our analysis of past activities, we recommend {recommended_product} because for {last_purchased_product}, which was recently involved. These have been co-involved {json_for_summary.get("count", 0)} times in historical activities. Approximately {json_for_summary.get("percent", 0)}% of activities involving {recommended_product} also include {last_purchased_product}. The likelihood for the user to be interested in {recommended_product} is {isLow} {purchase_probability}%, based on past behavior."""
        return summary_text

    def next_buy_prompt(self, recommended_product, last_purchased_product, json_for_summary):
        prompt = f""" Given below are the descriptions of keys of an input json derived for a user and their 
                          recommended product and the actual input json. Based on you understanding of the json 
                          schema, generate a short summary on the input json in professional manner. 

                        Sample Input:{{"last_purchased_product": "Product_2", "recommended_product": "Product_1", 'purchase_probability': 90, 
                                        'category_type': 'Next Buy',
                                        "module": {{"what_module": "room", "whom_module": "guest", "linking_module": "bookings" }}}}

                        Sample Summary: Based on our analysis of the guest's booking history, we recommend Product_1 because the guest's recent booking of Product_2 typically follows a sequence that often leads to Product_1. This pattern is observed across many guests, indicating a strong likelihood that Product_1 is the next logical choice based on their booking history, with a booking probability of 90%.

                        Sample Input:{{"last_purchased_product": "Product_2", "recommended_product": "Product_1", 'purchase_probability': 7, 
                                'category_type': 'Next Buy', "module": {{ "what_module": "product", "whom_module": "contact", "linking_module": "deals" }}}}

                        Sample Summary: Based on our analysis of the contact's deal history, we recommend Product_1 because the contact's recent deal involving Product_2 typically follows a sequence that often leads to Product_1. This pattern is observed across many contacts, indicating a weak likelihood that Product_1 is the next logical choice based on their deal history, with a deal probability of 7%.

                        
                        Instructions:
                            recommended_product: product to be recommended to the user.
                            last_purchased_product: last purchased product of the user.
                            category_type = "Next Buy" : It is the item that is predicted to be logical next 
                            choice based on patterns observed in buying behavior.
                            purchase_probability: It is the likelihood (in percentage) that the user will be 
                            interested in the recommended product based on past behavior.
                            module: what_module (what kind of offering), whom_module (to whom it is given), linking_module (context/dataset linking what and whom)

                        Don't use the word "Frequently" and predominantly use "Subsequent Product Recommendation,
                        Sequential Suggestion, Next-In-Line Suggestion". Strictly generate only the summary.
                        Don't use the word "purchase" unnecessarily, understand the context with the help of the modules and generate the summary.

                        Only if the modules are not meaningful or do not significantly impact the context, the summary should be generalized and don't mention the module names in the summary.

                        Input: {json_for_summary}

                        Summary: """

        summary_text = self.__llm_request(prompt)
        validation = self.validate_llm_output(summary_text, ['Product_1', 'Product_2'])
        if validation:
            summary_text = self.__product_pattern(recommended_product, last_purchased_product, summary_text)
        else:
            likelihood = "strong"
            purchase_probability = json_for_summary.get('purchase_probability', 0)
            if purchase_probability<=20:
                likelihood = "weak"
            summary_text = f"""Based on our analysis of past activities, the recommendation was made because recent activities involving {last_purchased_product} typically follow a sequence that often leads to {recommended_product}. This pattern is observed across many users, indicating a {likelihood} likelihood that {recommended_product} is the next logical choice based on past behavior, with a likelihood of {purchase_probability}%."""
        return summary_text

    def validate_llm_output(self, prompt_output, required_words=None):
        """
        Validates that the prompt output contains no JSON, code, or other non-language elements,
        and that all specified words or patterns are present in the output.

        Parameters:
        - prompt_output (str): The generated output to validate.
        - required_words (list of str): List of words or regex patterns that must be present in the output.

        Returns:
        - bool: True if the output is valid and contains all required words or patterns, False otherwise.
        - str: A message describing the validation result.
        """

        # Regular expressions to detect JSON, code snippets, or other structured data
        if required_words is None:
            required_words = ["product_1", "product_2"]
        json_pattern = re.compile(r'^\s*[{[][\s\S]*[}\]]\s*$', re.MULTILINE)  # Detect JSON-like structures
        code_pattern = re.compile(r'```[\s\S]*```|`[\s\S]+`', re.MULTILINE)  # Detect code blocks or inline code
        special_chars_pattern = re.compile(r'[{}[\]()<>]',
                                           re.MULTILINE)  # Detect special characters commonly used in code
        url_pattern = re.compile(r'https?://\S+', re.MULTILINE)  # Detect URLs

        # Check for JSON-like structures
        if json_pattern.search(prompt_output):
            return False

        # Check for code snippets (multi-line or inline)
        if code_pattern.search(prompt_output):
            return False

        # Check for unusual special characters
        if special_chars_pattern.search(prompt_output):
            return False

        # Check for URLs
        if url_pattern.search(prompt_output):
            return False

        # Check that all required words or patterns are present
        if required_words:
            for word in required_words:
                if not re.search(r'\b' + re.escape(word) + r'\b', prompt_output):
                    return False

        if len(prompt_output.split()) > 250:
            return False

        return True

    def __next_buy_summary(self, user_ids, recommended_products, last_purchased_products, score_dict, model_name,
                           purchase_probability, modules):
        summary_result = []
        for i in range(len(user_ids)):
            user_id = user_ids[i]
            recommended_products_for_user = recommended_products[i]
            last_purchased_product = last_purchased_products[i]

            for j in range(len(recommended_products_for_user)):

                recommended_product = recommended_products_for_user[j]
                try:

                    json_for_summary = {
                        "last_purchased_product": "Product_2",
                        "recommended_product": "Product_1",
                        "purchase_probability": purchase_probability[i][j],
                        "category_type": "Next Buy",
                        "module": modules}
                    json_for_summary = {i: json_for_summary[i] for i in json_for_summary if json_for_summary[i] != 0}

                    summary_text = self.next_buy_prompt(recommended_product, last_purchased_product, json_for_summary)
                    summary_text = post_process_summary(summary=summary_text,
                                                        user_id=user_id,
                                                        recommended_product=recommended_product,
                                                        last_purchased_product=last_purchased_product)
                    output = finalize_summary(summary_text=summary_text, user_id=user_id, recommended_product=recommended_product)
                    # output = {'user_id': user_id,
                    #           'recommended_product': recommended_product,
                    #           'summary': summary_text,
                    #           'message': 'success'}
                except Exception as e:
                    output = {'user_id': user_id,
                              'recommended_product': recommended_product,
                              'summary': {},
                              'message': e}

                summary_result.append(output)

        return summary_result

    def __product_pattern(self, recommended_product, last_purchased_product, summary_text):
        pattern_1 = r'Product_1'
        pattern_2 = r'Product_2'

        def replace_product1(x):
            return f'{recommended_product}'

        def replace_product(x):
            return f'{last_purchased_product}'

        new_text = re.sub(pattern_1, replace_product1, summary_text)
        new_text = re.sub(pattern_2, replace_product, new_text)
        return new_text

    def __temp_product_pattern(self, recommended_product, last_purchased_product, summary_text):
        pattern_1 = r'Product_1'
        pattern_2 = r'Product_2'
        # print(pattern_2, recommended_product, last_purchased_product)
        new_text = re.sub(pattern_1, recommended_product, summary_text)
        new_text = re.sub(pattern_2, last_purchased_product, new_text)
        return new_text

    def __bought_together_summary(self, user_ids, recommended_product_only, recommended_product_and_counts,
                                  last_purchased_products,
                                  top_recommended_product_count,
                                  category_type,
                                  purchase_probability, model_name, modules):

        recommended_product_and_counts_new = []
        purchase_probability_new = []
        for idx in range(len(recommended_product_only)):
            c = {i: recommended_product_and_counts[idx][i] for i in recommended_product_and_counts[idx] if
                 i in recommended_product_only[idx]}
            recommended_product_and_counts_new.append(c)

            val = {recommended_product_only[idx][i]: purchase_probability[idx][i] for i in
                   range(len(recommended_product_only[idx]))}
            purchase_probability_new.append(val)
        recommended_product_and_counts = recommended_product_and_counts_new
        purchase_probability = purchase_probability_new
        summary_result = []
        for i in range(len(user_ids)):
            user_id = user_ids[i]
            recommended_products_for_user_and_count = recommended_product_and_counts[i]
            products_list = list(recommended_products_for_user_and_count.keys())
            last_purchased_product = last_purchased_products[i]
            for j in range(len(products_list)):

                result_summary_data = ''
                recommended_product = products_list[j]
                try:
                    count_of_recommended_product = recommended_products_for_user_and_count.get(recommended_product)
                    denominator = sum(top_recommended_product_count[i])
                    if denominator == 0:
                        denominator = 1
                    involvement_score = round(count_of_recommended_product / denominator, 2) * 100

                    if category_type == "FREQUENT_BUY":
                        if model_name == 'PIXIE_FB':
                            json_for_summary = {"last_purchased_product": "Product_2",
                                                "recommended_product": "Product_1",
                                                "purchase_probability": purchase_probability[i].get(
                                                    recommended_product),
                                                "category_type": "Frequently Bought together",
                                                "percent": involvement_score,
                                                "module": modules}
                            # json_for_summary = {i: json_for_summary[i] for i in json_for_summary if
                            #                     json_for_summary[i] != 0}
                            result_summary_data = self.frequently_bought_together_prompt(json_for_summary,
                                                                                         recommended_product,
                                                                                         last_purchased_product,
                                                                                         is_pixie=True)


                        else:
                            json_for_summary = {"last_purchased_product": "Product_2",
                                                "recommended_product": "Product_1",
                                                "purchase_probability": purchase_probability_new[i].get(
                                                    recommended_product),
                                                "category_type": "Frequently Bought together",
                                                "count": count_of_recommended_product,
                                                "percent": involvement_score,
                                                "module": modules}
                            json_for_summary = {i: json_for_summary[i] for i in json_for_summary if
                                                json_for_summary[i] != 0}
                            result_summary_data = self.frequently_bought_together_prompt(json_for_summary,
                                                                                         recommended_product,
                                                                                         last_purchased_product)

                    if category_type == "CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT":
                        if model_name == 'PIXIE_CWBAB':
                            json_for_summary = {
                                "last_purchased_product": "Product_2",
                                "recommended_product": "Product_1",
                                "purchase_probability": purchase_probability[i].get(recommended_product),
                                "category_type": "Customer who bought also bought",
                                "percent": involvement_score,
                                "module": modules}
                            json_for_summary = {i: json_for_summary[i] for i in json_for_summary if
                                                json_for_summary[i] != 0}
                            result_summary_data = self.customer_who_bought_also_bought_prompt(recommended_product,
                                                                                              last_purchased_product,
                                                                                              json_for_summary,
                                                                                              is_pixie=True)

                        else:
                            json_for_summary = {
                                "last_purchased_product": "Product_2",
                                "recommended_product": "Product_1",
                                "purchase_probability": purchase_probability[i].get(recommended_product),
                                "category_type": "Customer who bought also bought",
                                "count": count_of_recommended_product,
                                "percent": involvement_score,
                                "module": modules}
                            json_for_summary = {i: json_for_summary[i] for i in json_for_summary if
                                                json_for_summary[i] != 0}
                            result_summary_data = self.customer_who_bought_also_bought_prompt(recommended_product,
                                                                                              last_purchased_product,
                                                                                              json_for_summary)
                    result_summary_data = post_process_summary(summary=result_summary_data,
                                                               user_id=user_id,
                                                               recommended_product=recommended_product,
                                                               last_purchased_product=last_purchased_product)
                    output = finalize_summary(summary_text=result_summary_data, user_id=user_id, recommended_product=recommended_product)

                    # output = {'user_id': user_id,
                    #           'recommended_product': recommended_product,
                    #           'summary': result_summary_data,
                    #           'message': 'success'}

                except Exception as e:
                    output = {'user_id': user_id,
                              'recommended_product': recommended_product,
                              'summary': {},
                              'message': e}

                summary_result.append(output)
        return summary_result

    def get_summary_FB(self, summary_input, col_mapping):

        def validate_firstbuy_llm_output(prompt_output):
            """
            Validates that the prompt output contains no JSON, code, or other non-language elements,
            and that all specified words or patterns are present in the output.

            Parameters:
            - prompt_output (str): The generated output to validate.
            - required_words (list of str): List of words or regex patterns that must be present in the output.

            Returns:
            - bool: True if the output is valid and contains all required words or patterns, False otherwise.
            - str: A message describing the validation result.
            """

            # Regular expressions to detect JSON, code snippets, or other structured data
            json_pattern = re.compile(r'^\s*[{[][\s\S]*[}\]]\s*$', re.MULTILINE)  # Detect JSON-like structures
            code_pattern = re.compile(r'```[\s\S]*```|`[\s\S]+`', re.MULTILINE)  # Detect code blocks or inline code
            special_chars_pattern = re.compile(r'[{}[\]()<>]',
                                               re.MULTILINE)  # Detect special characters commonly used in code
            url_pattern = re.compile(r'https?://\S+', re.MULTILINE)  # Detect URLs

            # Check for JSON-like structures
            if json_pattern.search(prompt_output):
                return False

            # Check for code snippets (multi-line or inline)
            if code_pattern.search(prompt_output):
                return False

            # Check for unusual special characters
            if special_chars_pattern.search(prompt_output):
                return False

            # Check for URLs
            if url_pattern.search(prompt_output):
                return False

            if len(prompt_output.split()) > 250:
                return False

            return True

        summary_result = []

        for inp in summary_input:
            def transform_matching_attributes(data, column_mapping):
                for record in data:
                    if 'matching_attributes' in record:
                        for attributes in record['matching_attributes']:
                            for original_key in list(attributes.keys()):
                                if original_key in column_mapping:
                                    new_key = column_mapping[original_key]
                                    attributes[new_key] = attributes.pop(original_key)


            transform_matching_attributes(summary_input, col_mapping) 
            prompt = f"""Given below are the descriptions of keys of an input json derived for a user and their recommended product and the actual input json. Based on you understanding of the json schema, generate a short summary on the input json in professional manner. 

                        Input json description:

                        - reas_user_id: The identifier for the user receiving the recommendation.
                        - reas_product_id: The item being suggested for the user.
                        - product_appears_in_total_transaction_count: The frequency with which the product is being bought in overall transaction.
                        - purchase_probability: The percentage chance of the user purchasing the recommended product.
                        - reference_customers: list of top 3 reference(matching) customers ids for the current user considering their attributes.
                        - matching_attributes: corrsponding matching attributes of that reference customers. list of jsons considering key as attribute and values as attribute value.
                        - matching score: corresponding list of matching scores of those reference customers to the current user
                        - module: what_module (what kind of offering), whom_module (to whom it is given), linking_module (context/dataset linking what and whom)

                        This is a FIRST BUY or cold start recommendation for a user that doesn't have previous purchases.

                        Sample Input:
                        {{'reas_product_id': 922871000008331563,
                           'reference_customers': [
                               922871000008331476,
                               922871000008331478,
                               922871000008331480
                           ],
                           'matching_attributes': [
                               {{
                                   'favourite_food': 'popcorn'
                               }},
                               {{
                                   'city': 'madurai'
                               }},
                               {{
                                   'time_of_buying': '11:30 am'
                               }}
                           ],
                           'matching_scores': [
                               33,
                               24,
                               33
                           ],
                           'reas_user_id': 922871000008331474,
                           'purchase_probability': 25,
                           'product_count_in_total_transaction': 14,
                            'module': {{"what_module": "food", "whom_module": "customer", "linking_module": "orders"}}
                           }}
                           
                        Sample summary: We recommend 922871000008331563 for 922871000008331474, as it has been ordered 14 times, indicating its popularity among overall orders. The item is popular among customers who enjoy popcorn, reside in Madurai. The top three reference customers IDs 922871000008331476, 922871000008331478, and 922871000008331480, share similar attributes, with similarity scores of 33, 24, and 33 respectively. This recommendation aims to offer a personalised and appealing choice, with an estimated 25% likelihood of the customer making a order and finding it satisfactory.
                        
                        Don't modify the filed values in the generated summary.

                        Strictly utilize only the essential and contextually relevant matching attributes in the summary. Exclude the non-contributing attributes like system generated columns in summary.
                        
                        Don't use the word "product" or "purchase" or "transaction" or "item" unnecessarily.
                        Understand the modules and use relevant terms to describe and generate the summary.
                        

                        If module names don't add significant value to the summary, exclude them and ensure the summary is written in a way that is universally applicable, regardless of the specific module names.

                        input:{inp}
                        summary: Based on the input json in natural language
                        """
            try:
                summary_text = self.__llm_request(prompt)
                if isinstance(summary_text, str):
                    summary_text = summary_text.strip()

                if validate_firstbuy_llm_output(summary_text):
                    summary_text = post_process_fb_summary(summary=summary_text, summary_inp=inp)

                # output = {'user_id': inp['reas_user_id'],
                #           'recommended_product': inp['reas_product_id'],
                #           'summary': summary_text,
                #           'message': 'success'}
                    output = finalize_summary_FB(summary_text=summary_text, user_id=inp['reas_user_id'], recommended_product=inp['reas_product_id'])

                else:
                    # Default summary template
                    default_summary = f"We recommend {inp['reas_product_id']} for {inp['reas_user_id']}. This choice has been chosen {inp['product_count_in_total_transaction']} times overall, indicating its popularity. The top three reference users with similar attributes have scores of {inp['matching_scores'][0]}, {inp['matching_scores'][1]}, and {inp['matching_scores'][2]} respectively. There is an estimated {inp['purchase_probability']}% likelihood of the user choosing this item and finding it satisfactory."
                    # output = {'user_id': inp['reas_user_id'],
                    #           'recommended_product': inp['reas_product_id'],
                    #           'summary': default_summary,
                    #           'message': 'default summary used'}
                    output = finalize_summary(summary_text=default_summary, user_id=inp['reas_user_id'], recommended_product=inp['reas_product_id'])

            except Exception as e:
                output = {'user_id': inp['reas_user_id'],
                          'recommended_product': inp['reas_product_id'],
                          'summary': {},
                          'message': str(e)}

            summary_result.append(output)

        return summary_result

    def get_summary(self, input_data: SummaryInput):
        summary = []
        user_ids = input_data.get_user_ids()
        recommended_products = input_data.get_recommended_products()
        last_purchased_products = input_data.get_last_purchased_products()
        recommended_products_with_count = input_data.get_recommended_products_with_count()
        purchase_probability = input_data.get_purchase_probability()
        recommended_product_with_score = input_data.get_recommended_product_with_score()
        category_type = input_data.get_category_type()
        model_name = input_data.get_model_name()
        modules = input_data.get_modules()
        top_recommended_product_count = input_data.get_top_recommended_product_count()
        if category_type == "NEXT_BUY":
            summary = self.__next_buy_summary(user_ids, recommended_products, last_purchased_products,
                                              recommended_product_with_score,
                                              model_name,
                                              purchase_probability, modules)
        elif category_type == 'FREQUENT_BUY' or category_type == 'CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT':
            summary = self.__bought_together_summary(user_ids, recommended_products, recommended_products_with_count,
                                                     last_purchased_products,
                                                     top_recommended_product_count,
                                                     category_type,
                                                     purchase_probability, model_name, modules)
        return summary

    def get_rebuy_summary(self, prompt_input):
        def validate_rebuy_llm_output(prompt_output):
            """
            Validates that the prompt output contains no JSON, code, or other non-language elements,
            and that all specified words or patterns are present in the output.

            Parameters:
            - prompt_output (str): The generated output to validate.
            - required_words (list of str): List of words or regex patterns that must be present in the output.

            Returns:
            - bool: True if the output is valid and contains all required words or patterns, False otherwise.
            - str: A message describing the validation result.
            """

            # Regular expressions to detect JSON, code snippets, or other structured data
            json_pattern = re.compile(r'^\s*[{[][\s\S]*[}\]]\s*$', re.MULTILINE)  # Detect JSON-like structures
            code_pattern = re.compile(r'```[\s\S]*```|`[\s\S]+`', re.MULTILINE)  # Detect code blocks or inline code
            special_chars_pattern = re.compile(r'[{}[\]()<>]',
                                               re.MULTILINE)  # Detect special characters commonly used in code
            url_pattern = re.compile(r'https?://\S+', re.MULTILINE)  # Detect URLs

            # Check for JSON-like structures
            if json_pattern.search(prompt_output):
                return False

            # Check for code snippets (multi-line or inline)
            if code_pattern.search(prompt_output):
                return False

            # Check for unusual special characters
            if special_chars_pattern.search(prompt_output):
                return False

            # Check for URLs
            if url_pattern.search(prompt_output):
                return False

            if len(prompt_output.split()) > 250:
                return False

            return True

        user = prompt_input["user"]
        target_product = prompt_input["recommended_product"]
        nextBuyTime = prompt_input['nextBuyTime']
        Intervals = prompt_input['Intervals']
        Pattern_Type = prompt_input['Pattern_Type']
        count = prompt_input["count"]
        modules = prompt_input["modules"]

        what_module = modules['what_module']
        whom_module = modules['whom_module']
        linking_module = modules['linking_module']

        prompt_template = (
            f""" User, given below are the descriptions of keys of an input JSON derived and the modules for a {whom_module} and their recommended product, along with the actual input JSON. Based on your understanding of the JSON schema, generate a short summary on the input JSON that I can provide to my end users.

            Keys:
            count: Number of times the product has been repurchased.
            nextBuyTime: The date on which the {whom_module} is expected to make a repurchase of a product found by the Repeat Product Recommender.
            Intervals: Represents the list of intervals of days between which a {whom_module} has repurchased products.
            Pattern_Type: Based on the analysis of intervals pattern, it is identified into two types: Sequential pattern and Perfect pattern.
            modules: what_module: Kind of offering, whom_module: To whom it is given, linking_module: Context/dataset linking what and whom.

            If the {whom_module}'s {linking_module} intervals follow a sequential cycle, it is a Sequential pattern. If the intervals are approximately equal, it is a Perfect pattern.

            Sample Input: {{
                "count": 9,
                "nextBuyTime": "2022-01-16",
                "Intervals": [21, 22, 23, 21, 22],
                "Pattern_Type": "Perfect Pattern",
                "modules": {{
                    "what_module": "room",
                    "whom_module": "guest",
                    "linking_module": "bookings"
                }}
            }}
            Sample summary: Based on our analysis of the guest's booking history, we recommend highlighting this room, which they have rebooked 9 times. Our prediction models show they're likely to rebook it on January 16, 2022, following a consistent pattern of booking it every 21 days.

            Sample Input: {{
                "count": 11,
                "nextBuyTime": "2022-01-16",
                "Intervals": [4, 5, 4, 5],
                "Pattern_Type": "Sequential Pattern",
                "modules": {{
                    "what_module": "food",
                    "whom_module": "customer",
                    "linking_module": "orders"
                }}
            }}
            Sample summary: Based on our analysis of the customer's ordering history, we recommend highlighting this food, which they have reordered 11 times. Our prediction models suggest they're likely to reorder this food on January 16, 2022. This is based on a consistent cycle of ordering every 4 to 5 days.
            Don't use the word "repurchase" unnecessarily.
            Stick to the sample summary format.
            If the module names are meaningless or generic, make the summary generic using only generic words and omit mentioning the module names.
            Avoid mentioning the module names separately.
            Don't use the word "purchase" unnecessarily.
            Ensure that there are no special characters or unnecessary characters make it straightforward.
            
            Input: {prompt_input}
            Summary: Based on the input JSON,
            """
            )
        try:
            summary_text = self.__llm_request(prompt_template)
            if validate_rebuy_llm_output(summary_text):
                summary_text = post_process_rebuy_summary(summary_text, prompt_input)
                output = finalize_summary(summary_text=summary_text, user_id=user, recommended_product=target_product)

                # output = {'user_id': user,
                #             'recommended_product': target_product,
                #             'summary': summary_text,
                #             'message': 'success'}
            else:
                if Pattern_Type == "Perfect Pattern":
                    summary_text = f"Based on our analysis of the {whom_module}'s {linking_module} history, we recommend highlighting this {what_module}, which they have reselected {count} times. Our prediction models show they're likely to repurchase it on {nextBuyTime}, following a consistent pattern of buying it every {Intervals} days."
                elif Pattern_Type == "Sequential Pattern":
                    summary_text = f"Based on our analysis of the {whom_module}'s {linking_module} history, we recommend highlighting this {what_module}, which they have reselected {count} times. Our prediction models suggest they're likely to repurchase this {what_module} on {nextBuyTime}. This is based on a consistent cycle of repurchasing every {Intervals} days."
                output = finalize_summary(summary_text=summary_text, user_id=user, recommended_product=target_product)
                # output = {'user_id': user,
                #           'recommended_product': target_product,
                #           'summary': summary_text,
                #           'message': 'success'}
        except Exception as e:
            output = {'user_id': user,
                      'recommended_product': target_product,
                      'summary': {},
                      'message': e}
        return output


if __name__ == "__main__":
    # user_ids = [922871000008331473, 922871000008331474]
    # recommended_products = [[922871000008331562, 922871000008331563], [922871000008331563]]
    # purchase_probabilities = [[23, 21], [20]]
    # last_purchased = [1, 2]

    # print("subseq MODEL")
    # data = SummaryInput()
    # algorithm = 'SUBSEQ'
    # data.set_user_ids(user_ids)
    # data.set_recommended_products(recommended_products)
    # data.set_model_name(algorithm)
    # data.set_category_type('NEXT_BUY')
    # data.set_purchase_probability(purchase_probabilities)
    # data.set_last_purchased_product(last_purchased)
    # # recommended_product_with_score = [{'product_1': 0.34, 'product_2': 0.53}]
    # # data.set_recommended_product_with_score(recommended_product_with_score)
    obj = SummaryModelPredict()

    # # print(json.dumps(obj.get_summary(data), indent=5))

    
    # user_id = ['user_1']
    # recommended_product = [['product_1', 'product_2']]
    # purchase_probability = [[90, 89]]
    # last_purchased_products = ['ProductX']
    # modules = [{"what_module": "food", "whom_module": "customer", "linking_module": "orders"}]
    
    # # Next Buy
    # data = SummaryInput()
    # score_dict = [{'product_1': 0.34, 'product_2': 0.53}]
    # algorithm = 'SUBSEQ'  # 'din'
    # data.set_user_ids(user_id)
    # data.set_recommended_products(recommended_product)
    # data.set_model_name(algorithm)
    # data.set_category_type('NEXT_BUY')
    # data.set_purchase_probability(purchase_probability)
    # data.set_last_purchased_product(last_purchased_products)
    # recommended_product_with_score = [{'product_1': 20, 'product_2': 3}]
    # data.set_recommended_product_with_score(recommended_product_with_score)
    # data.set_modules(modules)
    # obj = SummaryModelPredict()
    # print(json.dumps(obj.get_summary(data), indent=5))
    #
    # # Next Buy
    # print("DIN MODEL")
    # data = SummaryInput()
    # algorithm = 'DIN'
    # data.set_user_ids(user_id)
    # data.set_recommended_products(recommended_product)
    # data.set_model_name(algorithm)
    # data.set_category_type('NEXT_BUY')
    # data.set_purchase_probability(purchase_probability)
    # data.set_last_purchased_product(last_purchased_products)
    # recommended_product_with_score = [{'product_1': 0.34, 'product_2': 0.53}]
    # data.set_recommended_product_with_score(recommended_product_with_score)
    # obj = SummaryModelPredict()
    # print(json.dumps(obj.get_summary(data), indent=5))
    #
    # # frequently_bought_together, CWBAB
    # recommended_product_and_count = [{'product_1': 20, 'product_2': 3}]
    # top_5_occured_product = [[20, 3, 1, 0]]
    # category_type = 'cwbab'
    
    # print("\n\n")
    # print("BOUGHT TOGETHER SUMMARY FB")
    # data = SummaryInput()
    # data.set_user_ids(user_id)
    # data.set_category_type('FREQUENT_BUY')
    # data.set_recommended_products(recommended_product)
    # data.set_model_name(algorithm)
    # data.set_purchase_probability(purchase_probability)
    # data.set_top_recommended_product_count(top_5_occured_product)
    # data.set_recommended_products_with_count(recommended_product_and_count)
    # data.set_last_purchased_product(last_purchased_products)
    # print(json.dumps(obj.get_summary(data), indent=5))
    #
    # print("BOUGHT TOGETHER SUMMARY CWBAB")
    # data = SummaryInput()
    # data.set_user_ids(user_id)
    # data.set_recommended_products(recommended_product)
    # data.set_model_name('PIXIE_CWBAB')
    # data.set_purchase_probability(purchase_probability)
    # data.set_category_type('CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT')
    # data.set_top_recommended_product_count(top_5_occured_product)
    # data.set_recommended_products_with_count(recommended_product_and_count)
    # data.set_last_purchased_product(last_purchased_products)
    # print(json.dumps(obj.get_summary(data), indent=5))
    #
    user_id = ['user_1']
    # recommended_product = [['Dessert']]
    # last_purchased_products = ['Meals']
    recommended_product = [['Blood Test']]
    last_purchased_products = ['General Checkup']
    # recommended_product = [['Suite room']]
    # last_purchased_products = ['Standard room']

    purchase_probability = [[11]]
    # modules = [{
    #             "what_module": "food",  
    #             "whom_module": "customer", 
    #             "linking_module": "orders"  
    #         }]
    modules = {
                "what_module": "treatment",  
                "whom_module": "patient", 
                "linking_module": "medical records"  
            }
    
    # modules = {
    #             "what_module": "room",  
    #             "whom_module": "guest", 
    #             "linking_module": "bookings"  
    #         }
    
    # modules = {
    #             "what_module": "module1",  
    #             "whom_module": "xxx", 
    #             "linking_module": "module3"  
    #         }

    data = SummaryInput()
    # score_dict = [{'Dessert': 0.34}]
    # # score_dict = [{'Blood Test': 0.34}]
    # score_dict = [{'Suite room': 0.34}]

    algorithm = 'SUBSEQ'  # 'din'
    data.set_user_ids(user_id)
    data.set_recommended_products(recommended_product)
    data.set_model_name(algorithm)
    data.set_category_type('NEXT_BUY')
    data.set_purchase_probability(purchase_probability)
    data.set_last_purchased_product(last_purchased_products)
    # recommended_product_with_score = [{'Dessert': 20}]
    recommended_product_with_score = [{'Blood Test': 20}]
    # recommended_product_with_score = [{'Suite room': 20}]    
    data.set_recommended_product_with_score(recommended_product_with_score)
    data.set_modules(modules)
    obj = SummaryModelPredict()
    # print(json.dumps(obj.get_summary(data), indent=5))

    # recommended_product_and_count = [{"Dessert": 3}]
    recommended_product_and_count = [{"Blood Test": 3}]
    # recommended_product_and_count = [{"Suite room": 3}]
    top_5_occured_product = [[9, 8, 7, 5, 3]]
    
    # print("BOUGHT TOGETHER SUMMARY FB")
    # data = SummaryInput()
    # data.set_user_ids(user_id)
    # data.set_category_type('FREQUENT_BUY')
    # data.set_recommended_products(recommended_product)
    # # data.set_model_name('PIXIE_FB')
    # data.set_model_name("SUBSEQ")
    # data.set_purchase_probability(purchase_probability)
    # data.set_top_recommended_product_count(top_5_occured_product)
    # data.set_recommended_products_with_count(recommended_product_and_count)
    # data.set_last_purchased_product(last_purchased_products)
    # data.set_modules(modules)
    # print(json.dumps(obj.get_summary(data), indent=5))

    # print("BOUGHT TOGETHER SUMMARY CWBAB")
    # data = SummaryInput()
    # data.set_user_ids(user_id)
    # data.set_recommended_products(recommended_product)
    # # data.set_model_name('PIXIE_CWBAB')
    # data.set_model_name('SUBSEQ')
    # data.set_purchase_probability(purchase_probability)
    # data.set_category_type('CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT')
    # data.set_top_recommended_product_count(top_5_occured_product)
    # data.set_recommended_products_with_count(recommended_product_and_count)
    # data.set_last_purchased_product(last_purchased_products)
    # data.set_modules(modules)
    # print(json.dumps(obj.get_summary(data), indent=5))

    # print("REBUY")
    # prompt_input = {
    #     "user": 12345,  # Example user ID
    #     "recommended_product": 67890,  # Example recommended product ID
    #     "nextBuyTime": "2024-12-25",  # Example next buy date
    #     "Intervals": [30, 28, 29, 30],  # Example intervals in days
    #     "Pattern_Type": "Perfect Pattern",  # Example pattern type
    #     "count": 15,
    #     "modules": {"what_module": "room", "whom_module": "guest", "linking_module": "bookings"}  # Example count of repurchases
    # }

    # prompt_input = {'user': 12345, 'nextBuyTime': '2022-01-16', 'Intervals': '[10,3,9,2,9,3,10,2]', 'Pattern_Type': 'Perfect Pattern', 'recommended_product': 67890, 'count': 15,
    #                 'modules': {
    #                                 "what_module": "food",  
    #                                 "whom_module": "customer", 
    #                                 "linking_module": "orders"  
    #                             }
    #                 }
    
    # prompt_input = {'user': 12345, 'nextBuyTime': '2022-01-16', 'Intervals': '[4, 5, 6, 5, 6, 4, 4, 5]', 'Pattern_Type': 'Perfect Pattern', 'recommended_product': 67890, 'count': 15,
    #                 'modules': {
    #                                 "what_module": "blood test",  
    #                                     "whom_module": "patient", 
    #                                     "linking_module": "medical records" 
    #                             }
    #                 }
    
    prompt_input = {'user': 12345, 'nextBuyTime': '2022-01-16', 'Intervals': '[10,3,9,2,9,3,10,2]', 'Pattern_Type': 'Perfect Pattern', 'recommended_product': 67890, 'count': 15,
                    'modules': {
                                    "what_module": "room",  
                                    "whom_module": "guest", 
                                    "linking_module": "bookings"  
                                }
                    }

    # prompt_input = {'user': 12345, 'nextBuyTime': '2022-01-16', 'Intervals': '[10,3,9,2,9,3,10,2]', 'Pattern_Type': 'Perfect Pattern', 'recommended_product': 67890, 'count': 15,
    #                 'modules': {
    #                                 "what_module": "module1",  
    #                                     "whom_module": "xxx", 
    #                                     "linking_module": "module3"  
    #                             }
    #                 }

    obj = SummaryModelPredict()
    res = obj.get_rebuy_summary(prompt_input)
    # print(json.dumps(res, indent=5))

#     res = obj.get_summary_FB([{
#     "reas_product_id": 922871000008331565,
#     "reference_customers": [
#         922871000008331474,
#         922871000008331476,
#         922871000008331478
#     ],
#     "matching_attributes": [{}, {}, {}],
#     "matching_scores": [
#         30,
#         31,
#         33
#     ],
#     "reas_user_id": 922871000008331473,
#     "purchase_probability": 21,
#     "product_count_in_total_transaction": 9,
#     "modules": {
#         "what_module": "food",
#         "whom_module": "customer",
#         "linking_module": "orders"
#     }
# }])
    # res = obj.get_summary_FB (summary_input=[{
    #     "reas_product_id": 922871000008331565,
    #     "reference_customers": [
    #         922871000008331474,
    #         922871000008331476,
    #         922871000008331478
    #     ],
    #     "matching_attributes": [
    #         {
    #             "c1": "vegetarian",
    #             "c2": "weekly",
    #             "c3": 50
    #         },
    #         {
    #             "c1": "vegan",
    #             "c2": "monthly",
    #             "c3": 40
    #         },
    #         {
    #             "c1": "gluten-free",
    #             "c2": "bi-weekly",
    #             "c3": 60
    #         }
    #     ],
    #     "matching_scores": [
    #         33,
    #         30,
    #         35
    #     ],
    #     "reas_user_id": 922871000008331473,
    #     "purchase_probability": 35,
    #     "product_count_in_total_transaction": 2,
    #     "modules": {
    #         "what_module": "food",
    #         "whom_module": "customer",
    #         "linking_module": "orders"
    #     }
    # }], 
    # col_mapping={
    #     "c1": "DIETARY_PREFERENCES",
    #     "c2": "FREQUENCY_OF_ORDERS",
    #     "c3": "AVERAGE_ORDER_VALUE"
    # })
    # res = obj.get_summary_FB (                          [{
    #     "reas_product_id": 922871000008331565,
    #     "reference_customers": [
    #         922871000008331474,
    #         922871000008331476,
    #         922871000008331478
    #     ],
    #     "matching_attributes": [{}, {}, {}],
    #     "matching_scores": [
    #         30,
    #         31,
    #         33
    #     ],
    #     "reas_user_id": 922871000008331473,
    #     "purchase_probability": 1,
    #     "product_count_in_total_transaction": 5,
    #     "modules": {
    #         "what_module": "treatment",
    #         "whom_module": "patient",
    #         "linking_module": "medical records"
    #     }
    # }])
    res = obj.get_summary_FB(summary_input=[{
        "reas_product_id": 922871000008331565,
        "reference_customers": [
            922871000008331474,
            922871000008331476,
            922871000008331478
        ],
        "matching_attributes": [
            {
            "c1": "hypertension",
            "c2": "penicillin",
            "c3": "monthly"
            },
            {
                "c1": "hypertension",
                "c2": "sulfa drugs",
                "c3": "bi-monthly"
            },
            {
                "c1": "asthma",
                "c2": "latex",
                "c3": "quarterly"
            }
        ],
        "matching_scores": [
            33,
            35,
            30
        ],
        "reas_user_id": 922871000008331473,
        "purchase_probability": 23,
        "product_count_in_total_transaction": 15,
        "modules": {
            "what_module": "treatment",
            "whom_module": "patient",
            "linking_module": "medical records"
        }
    }], col_mapping = {
        "c1": "medical history",
        "c2": "allergies",
        "c3": "frequency of visits"
    })
    # res = obj.get_summary_FB (summary_input=[{
    #     "reas_product_id": 922871000008331565,
    #     "reference_customers": [
    #         922871000008331474,
    #         922871000008331476,
    #         922871000008331478
    #     ],
    #     "matching_attributes": [{}, {}, {}],
    #     "matching_scores": [
    #         30,
    #         31,
    #         33
    #     ],
    #     "reas_user_id": 922871000008331473,
    #     "purchase_probability": 80,
    #     "product_count_in_total_transaction": 7,
    #     "modules": {
    #         "what_module": "room",
    #         "whom_module": "guest",
    #         "linking_module": "bookings"
    #     }
    # }], col_mapping={})
    # res = obj.get_summary_FB([{
    #     "reas_product_id": 922871000008331565,
    #     "reference_customers": [
    #         922871000008331474,
    #         922871000008331476,
    #         922871000008331478
    #     ],
    #     "matching_attributes": [
    #         {
    #             "PREFERRED_ROOM_TYPE": "suite",
    #             "FREQUENCY_OF_STAYS": "monthly",
    #             "LOYALTY_PROGRAM_STATUS": "gold"
    #         },
    #         {
    #             "PREFERRED_ROOM_TYPE": "deluxe",
    #             "FREQUENCY_OF_STAYS": "bi-monthly",
    #             "LOYALTY_PROGRAM_STATUS": "silver"
    #         },
    #         {
    #             "PREFERRED_ROOM_TYPE": "standard",
    #             "FREQUENCY_OF_STAYS": "quarterly",
    #             "LOYALTY_PROGRAM_STATUS": "bronze"
    #         }
    #     ],
    #     "matching_scores": [
    #         30,
    #         33,
    #         35
    #     ],
    #     "reas_user_id": 922871000008331473,
    #     "purchase_probability": 13,
    #     "product_count_in_total_transaction": 65,
    #     "modules": {
    #         "what_module": "room",
    #         "whom_module": "guest",
    #         "linking_module": "bookings"
    #     }
    # }])
    # res = obj.get_summary_FB (summary_input=[{
    #     "reas_product_id": 922871000008331565,
    #     "reference_customers": [
    #         922871000008331474,
    #         922871000008331476,
    #         922871000008331478
    #     ],
    #     "matching_attributes": [{}, {}, {}],
    #     "matching_scores": [
    #         30,
    #         31,
    #         33
    #     ],
    #     "reas_user_id": 922871000008331473,
    #     "purchase_probability": 50,
    #     "product_count_in_total_transaction": 15,
    #     "modules": {
    #         "what_module": "module1",
    #         "whom_module": "xxx",
    #         "linking_module": "module3"
    #     }
    # }], col_mapping={})
    print(json.dumps(res, indent=5))





