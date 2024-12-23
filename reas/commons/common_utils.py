import logging
import threading
from resources.handlers.cache.crm_intellingencepy_cache_util import CrmIntelligencePyCacheUtil

LOGGER = logging.getLogger("REAS - Common Utils")


def load_object_from_pycache(segment_name, key, bucket_name=None, is_pickle_needed=False, lazy_load_from_zos=False):

    def load_from_zos():
        LOGGER.info(f"LazyLoader ::: Lazy loading key : {key} from ZOS in a separate thread...")
        CrmIntelligencePyCacheUtil.get(segment_name=segment_name, key_name=key, bucket_name=bucket_name, is_pickle_needed=is_pickle_needed)
        LOGGER.info(f"LazyLoader ::: Lazy Loaded from ZOS successfully ::: Object with key : {key}...")

    def lazy_load():
        is_lazy_loading_already_going_on = CrmIntelligencePyCacheUtil.get(
            segment_name=segment_name,
            key_name=f"lazy_loading_{key}"
        )
        if is_lazy_loading_already_going_on:
            LOGGER.info(f"###### LazyLoader ::: Lazy loading already going on for the key : {key}... ######")
            return
        else:
            # LazyLoading Logic
            LOGGER.info(f"##### Lazy Loading initiated for key : {key} #####")
            CrmIntelligencePyCacheUtil.put(segment_name=segment_name, key_name=f"lazy_loading_{key}", value=True)
            worker_thread = threading.Thread(target=load_from_zos)  # Load from ZOS
            worker_thread.start()
            CrmIntelligencePyCacheUtil.put(segment_name=segment_name, key_name=f"lazy_loading_{key}", value=False)
            LOGGER.info(f"##### Lazy Loading completed for Key : {key} #####")
            return

    if segment_name and key:
        if bucket_name and lazy_load_from_zos:
            zos_key_name = f"{bucket_name}_{key}"
            LOGGER.info(f"###### Custom read_object_from_pycache ::: Lazy loading enabled :::: key : {key} :::: Bucket_Name : {bucket_name} ######")
            # This line has issue. It is returning in bytes.
            # cached_value = CrmIntelligencePyCacheUtil.pycache_instances[segment_name].get(zos_key_name)

            # This line is working. Returning the expected object.
            cached_value = CrmIntelligencePyCacheUtil.get(segment_name=segment_name, key_name=zos_key_name, bucket_name=None, is_pickle_needed=is_pickle_needed)
            LOGGER.info(f"###### Custom read_object_from_pycache ::: Previously set object is loaded from pycache for key : {key} ######")

            is_set_force_load = CrmIntelligencePyCacheUtil.is_force_load_from_zos(segment_name, zos_key_name)
            if is_set_force_load or cached_value is None:
                LOGGER.info(f"##### Lazy Loading called. Reason : {f'Set Force Load is set for the key :{zos_key_name}' if is_set_force_load else 'Previous Value is None'}")
                lazy_load()
            return cached_value
        else:
            LOGGER.info(f"Custom read_object_from_pycache ::: No Lazy Loading :::: key : {key} :::: Bucket_Name : {bucket_name}")
            cached_value = CrmIntelligencePyCacheUtil.get(
                segment_name=segment_name,
                key_name=key,
                bucket_name=bucket_name,
                is_pickle_needed=is_pickle_needed
            )
            LOGGER.info(f"Custom read_object_from_pycache ::: Object loaded from pycache for key : {key} is : {type(cached_value)}")
            return cached_value
    else:
        LOGGER.exception(f"Pycache Loader ::: Segment name : {segment_name} and Key : {key} should not be None.")
        return None


