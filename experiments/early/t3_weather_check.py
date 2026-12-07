from datetime import datetime, timedelta
from hytwin.simulation.scenario import Scenario
from hytwin.network.network_twin import NetworkTwin
topo = Scenario.from_yaml("config/italy_network_pilot.yaml").topology()
for start in (datetime(2024, 1, 15), datetime(2024, 7, 15)):
    tw = NetworkTwin(topo, seed=1); ts = start; T = []
    for k in range(144*2):
        tw.step(600, ts); T.append(tw.last_weather["milano"]["temperature_c"]); ts += timedelta(seconds=600)
    print(start.date(), "Milano T: step0 %.1f, mean h0-6 %.1f, mean day1 %.1f, mean day2 %.1f" % (T[0], sum(T[:36])/36, sum(T[:144])/144, sum(T[144:])/144))
