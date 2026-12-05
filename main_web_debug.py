if __name__ == "__main__":
    from src.windows_process import use_command_process
    use_command_process()

    from config import config
    from ok import OK

    config = config
    config["debug"] = True
    config["gui"] = {
        "type": "web",
        "launch_mode": "pywebview",  # default
    }
    ok = OK(config)
    ok.start()
