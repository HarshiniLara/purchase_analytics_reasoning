import logging


class RebuyLogger:
    """
    return format
        [class_name] - timestamp - log level - message
    """
    def __init__(self, class_name=None):
        self.logger = logging.getLogger('custom_logger')
        self.logger.setLevel(logging.WARNING)

        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.DEBUG)
        stream_handler.setFormatter(formatter)
        self.logger.addHandler(stream_handler)

        self.class_name = class_name

    def _get_formatted_message(self, message):
        formatted_message = f"REAS_REBUY ::  {message}"
        if self.class_name:
            formatted_message = f"[{self.class_name}] {formatted_message}"
        return formatted_message

    def info(self, message):
        formatted_message = self._get_formatted_message(message)
        self.logger.info(formatted_message)

    def log(self, level, message):
        formatted_message = self._get_formatted_message(message)
        if level == 'info':
            self.logger.info(formatted_message)
        elif level == 'debug':
            self.logger.debug(formatted_message)
        elif level == 'warning':
            self.logger.warning(formatted_message)
        elif level == 'error':
            self.logger.error(formatted_message)
        elif level == 'critical':
            self.logger.critical(formatted_message)
        else:
            raise ValueError("Invalid log level specified.")

    def exception(self, message):
        formatted_message = self._get_formatted_message(message)
        self.logger.exception(formatted_message)
