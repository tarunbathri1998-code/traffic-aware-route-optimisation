
import streamlit as st
import networkx as nx
import json
import zlib
import base64
import heapq
import folium
import pandas as pd
from pathlib import Path
from streamlit_folium import st_folium

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Traffic-Aware Route Optimisation",
    page_icon="🚚",
    layout="wide"
)

st.title("Traffic-Aware Route Optimisation")
st.caption(
    "Dijkstra's Shortest Path Algorithm | "
    "METR-LA Traffic Network"
)

# --------------------------------------------------
# LOAD PORTABLE NETWORK
# --------------------------------------------------

@st.cache_resource
def load_network():
    data_path = Path(__file__).parent / "portable_network.txt"

    encoded_data = data_path.read_text().strip()
    decoded_data = base64.b64decode(encoded_data)
    graph_data = json.loads(zlib.decompress(decoded_data))

    graph = nx.DiGraph()

    for node in graph_data["nodes"]:
        graph.add_node(
            node["id"],
            latitude=node["latitude"],
            longitude=node["longitude"]
        )

    for edge in graph_data["edges"]:
        graph.add_edge(
            edge["source"],
            edge["target"],
            distance_km=edge["distance_km"],
            morning_time_min=edge["morning_time_min"],
            afternoon_time_min=edge["afternoon_time_min"],
            evening_time_min=edge["evening_time_min"]
        )

    return graph


try:
    G = load_network()
except Exception as error:
    st.error(f"Could not load network data: {error}")
    st.stop()

# --------------------------------------------------
# CUSTOM DIJKSTRA ALGORITHM
# --------------------------------------------------

def dijkstra(graph, source, destination, weight, record_trace=False):

    distances = {node: float("inf") for node in graph.nodes}
    distances[source] = 0

    previous = {node: None for node in graph.nodes}
    priority_queue = [(0, source)]

    trace = []
    iteration = 0

    while priority_queue:

        current_distance, current_node = heapq.heappop(
            priority_queue
        )

        if current_distance > distances[current_node]:
            continue

        iteration += 1

        if record_trace:
            trace.append({
                "Iteration": iteration,
                "Operation": "Select node",
                "Current Node": current_node,
                "Neighbour": "-",
                "Edge Cost": "-",
                "Updated Cost": round(current_distance, 4)
            })

        if current_node == destination:
            break

        for neighbour in graph.successors(current_node):

            edge_weight = graph[current_node][neighbour][weight]
            new_distance = current_distance + edge_weight

            if new_distance < distances[neighbour]:

                distances[neighbour] = new_distance
                previous[neighbour] = current_node

                heapq.heappush(
                    priority_queue,
                    (new_distance, neighbour)
                )

                if record_trace:
                    trace.append({
                        "Iteration": iteration,
                        "Operation": "Relax edge",
                        "Current Node": current_node,
                        "Neighbour": neighbour,
                        "Edge Cost": round(edge_weight, 4),
                        "Updated Cost": round(new_distance, 4)
                    })

    if distances[destination] == float("inf"):
        return None, float("inf"), trace

    path = []
    current = destination

    while current is not None:
        path.append(current)
        current = previous[current]

    path.reverse()

    return path, distances[destination], trace


# --------------------------------------------------
# ROUTE METRICS
# --------------------------------------------------

def calculate_metrics(graph, path, time_weight):

    distance = 0
    travel_time = 0

    for i in range(len(path) - 1):

        edge = graph[path[i]][path[i + 1]]

        distance += edge["distance_km"]
        travel_time += edge[time_weight]

    return {
        "distance": distance,
        "time": travel_time,
        "connections": len(path) - 1
    }


# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

sensors = sorted(G.nodes())

st.sidebar.header("Route Configuration")

origin = st.sidebar.selectbox(
    "Origin sensor",
    sensors,
    index=sensors.index("717571")
)

destination = st.sidebar.selectbox(
    "Destination sensor",
    sensors,
    index=sensors.index("717469")
)

objective = st.sidebar.selectbox(
    "Routing objective",
    ["Fastest travel time", "Shortest distance"]
)

period = st.sidebar.selectbox(
    "Traffic period",
    ["Morning", "Afternoon", "Evening"]
)

time_weights = {
    "Morning": "morning_time_min",
    "Afternoon": "afternoon_time_min",
    "Evening": "evening_time_min"
}

if objective == "Fastest travel time":
    weight = time_weights[period]
else:
    weight = "distance_km"

st.sidebar.divider()

st.sidebar.subheader("Road Closure Scenario")

enable_closure = st.sidebar.checkbox(
    "Enable road closure"
)

closed_from = st.sidebar.selectbox(
    "Closed connection — From",
    sensors,
    index=sensors.index("717481")
)

closed_to = st.sidebar.selectbox(
    "Closed connection — To",
    sensors,
    index=sensors.index("717472")
)

show_trace = st.sidebar.checkbox(
    "Show Dijkstra execution trace"
)

# Persistent calculation state
if "calculate_route" not in st.session_state:
    st.session_state.calculate_route = False

def trigger_calculation():
    st.session_state.calculate_route = True

st.sidebar.button(
    "Calculate Route",
    type="primary",
    use_container_width=True,
    on_click=trigger_calculation
)

# --------------------------------------------------
# ROUTE CALCULATION
# --------------------------------------------------

if st.session_state.calculate_route:

    if origin == destination:
        st.warning("Origin and destination must be different.")

    elif enable_closure and closed_from == closed_to:
        st.warning("Select two different sensors for the closure.")

    elif enable_closure and not G.has_edge(closed_from, closed_to):
        st.warning("The selected directed connection does not exist.")

    else:

        original_path, original_cost, _ = dijkstra(
            G, origin, destination, weight
        )

        if original_path is None:
            st.error("No route exists in the original network.")

        else:

            scenario_graph = G.copy()

            if enable_closure:
                scenario_graph.remove_edge(
                    closed_from, closed_to
                )

            path, cost, trace = dijkstra(
                scenario_graph,
                origin,
                destination,
                weight,
                record_trace=show_trace
            )

            if path is None:
                st.error("No feasible route after the selected scenario.")

            else:

                metrics = calculate_metrics(
                    scenario_graph, path, time_weights[period]
                )

                original_metrics = calculate_metrics(
                    G, original_path, time_weights[period]
                )

                st.success("Route calculated successfully.")

                # ------------------------------------------
                # PERFORMANCE METRICS
                # ------------------------------------------

                st.subheader("Optimal Route Performance")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Distance",
                    f"{metrics['distance']:.4f} km"
                )

                c2.metric(
                    "Travel time",
                    f"{metrics['time']:.4f} min"
                )

                c3.metric(
                    "Connections",
                    metrics["connections"]
                )

                c4.metric(
                    "Sensors in route",
                    len(path)
                )

                st.markdown("**Selected route**")

                st.code(" → ".join(path))

                st.caption(
                    f"Optimisation objective value: {cost:.4f} "
                    + ("minutes" if objective == "Fastest travel time"
                       else "km")
                )

                # ------------------------------------------
                # CLOSURE COMPARISON
                # ------------------------------------------

                if enable_closure:

                    st.subheader("Road Closure Impact")

                    comparison = pd.DataFrame({
                        "Metric": [
                            "Distance (km)",
                            "Travel time (min)",
                            "Connections"
                        ],
                        "Original network": [
                            original_metrics["distance"],
                            original_metrics["time"],
                            original_metrics["connections"]
                        ],
                        "After closure": [
                            metrics["distance"],
                            metrics["time"],
                            metrics["connections"]
                        ]
                    })

                    st.dataframe(
                        comparison,
                        hide_index=True,
                        use_container_width=True
                    )

                    time_change = (
                        metrics["time"] - original_metrics["time"]
                    )

                    distance_change = (
                        metrics["distance"]
                        - original_metrics["distance"]
                    )

                    st.write(
                        f"**Travel-time change:** "
                        f"{time_change:+.4f} minutes"
                    )

                    st.write(
                        f"**Distance change:** "
                        f"{distance_change:+.4f} km"
                    )

                    if (
                        closed_from in original_path
                        and closed_to in original_path
                        and original_path.index(closed_to)
                        == original_path.index(closed_from) + 1
                    ):
                        st.info(
                            "The original optimal route used the "
                            "closed connection. Dijkstra has "
                            "identified an alternative route."
                        )
                    else:
                        st.info(
                            "The original optimal route did not "
                            "use the selected closed connection."
                        )

                # ------------------------------------------
                # ROUTE MAP
                # ------------------------------------------

                st.subheader("Geographical Route Visualisation")

                def get_coordinates(route):
                    return [
                        (
                            G.nodes[node]["latitude"],
                            G.nodes[node]["longitude"]
                        )
                        for node in route
                    ]

                original_coordinates = get_coordinates(original_path)
                selected_coordinates = get_coordinates(path)

                center = selected_coordinates[0]

                route_map = folium.Map(
                    location=center,
                    zoom_start=12,
                    tiles="CartoDB positron"
                )

                if enable_closure:
                    folium.PolyLine(
                        original_coordinates,
                        color="blue",
                        weight=4,
                        opacity=0.6,
                        tooltip="Original route"
                    ).add_to(route_map)

                folium.PolyLine(
                    selected_coordinates,
                    color="green",
                    weight=5,
                    opacity=0.9,
                    tooltip="Selected optimal route"
                ).add_to(route_map)

                folium.Marker(
                    selected_coordinates[0],
                    tooltip=f"Origin: {origin}",
                    icon=folium.Icon(color="green", icon="play")
                ).add_to(route_map)

                folium.Marker(
                    selected_coordinates[-1],
                    tooltip=f"Destination: {destination}",
                    icon=folium.Icon(color="red", icon="flag")
                ).add_to(route_map)

                if enable_closure:
                    closure_coordinates = get_coordinates(
                        [closed_from, closed_to]
                    )

                    folium.PolyLine(
                        closure_coordinates,
                        color="red",
                        weight=5,
                        dash_array="8, 8",
                        tooltip="Closed directed connection"
                    ).add_to(route_map)

                st_folium(
                    route_map,
                    use_container_width=True,
                    height=550
                )

                st.caption(
                    "Map lines connect sensor coordinates; they do "
                    "not represent actual road geometry."
                )

                # ------------------------------------------
                # EXECUTION TRACE
                # ------------------------------------------

                if show_trace:

                    st.subheader("Dijkstra Execution Trace")

                    trace_df = pd.DataFrame(trace)

                    selected_count = (
                        trace_df["Operation"] == "Select node"
                    ).sum()

                    relaxation_count = (
                        trace_df["Operation"] == "Relax edge"
                    ).sum()

                    t1, t2, t3 = st.columns(3)

                    t1.metric(
                        "Total operations",
                        len(trace_df)
                    )

                    t2.metric(
                        "Nodes selected",
                        selected_count
                    )

                    t3.metric(
                        "Successful relaxations",
                        relaxation_count
                    )

                    st.markdown("**First 10 operations**")

                    st.dataframe(
                        trace_df.head(10),
                        hide_index=True,
                        use_container_width=True
                    )

                    st.markdown("**Final 5 operations**")

                    st.dataframe(
                        trace_df.tail(5),
                        hide_index=True,
                        use_container_width=True
                    )

                    with st.expander("View complete execution trace"):
                        st.dataframe(
                            trace_df,
                            hide_index=True,
                            use_container_width=True
                        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Academic demonstration using the METR-LA traffic sensor "
    "network. Travel times are estimated from historical sensor "
    "speeds and do not represent actual freight trip observations."
)
