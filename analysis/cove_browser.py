"""Reuse the E35 UI checks with a disposable E36 service and simulated replies."""
from analysis import pier_live_browser as browser


if __name__ == '__main__':
    browser.SERVER = browser.SERVER.replace(
        'from experiments.pier_live import Journal, keel_live, HTML',
        'from experiments.cove_live import Journal\nfrom experiments.pier_live import keel_live, HTML'
    ).replace('pier_live_demo.e35', 'cove_demo.e36')
    browser.main()
