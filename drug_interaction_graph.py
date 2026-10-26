import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os

print("=" * 60)
print("DRUG INTERACTION KNOWLEDGE GRAPH")
print("=" * 60)

# ---------------------------------
# Create Output Folder
# ---------------------------------

os.makedirs("output", exist_ok=True)

# ---------------------------------
# Create Graph
# ---------------------------------

G = nx.Graph()

# Drugs
drugs = [
    "Warfarin",
    "Aspirin",
    "Fluconazole",
    "Clopidogrel",
    "Metformin"
]

# Enzymes
enzymes = [
    "CYP2C9",
    "CYP3A4"
]

# Conditions
conditions = [
    "Bleeding",
    "Liver Toxicity"
]

# ---------------------------------
# Add Nodes
# ---------------------------------

for drug in drugs:
    G.add_node(drug, type="Drug")

for enzyme in enzymes:
    G.add_node(enzyme, type="Enzyme")

for condition in conditions:
    G.add_node(condition, type="Condition")

# ---------------------------------
# Add Relationships
# ---------------------------------

G.add_edge(
    "Warfarin",
    "CYP2C9",
    severity="High"
)

G.add_edge(
    "Fluconazole",
    "CYP2C9",
    severity="High"
)

G.add_edge(
    "Aspirin",
    "Bleeding",
    severity="Medium"
)

G.add_edge(
    "Warfarin",
    "Bleeding",
    severity="High"
)

G.add_edge(
    "Clopidogrel",
    "Bleeding",
    severity="High"
)

G.add_edge(
    "Metformin",
    "CYP3A4",
    severity="Low"
)

# ---------------------------------
# Patient Medication List
# ---------------------------------

patient_meds = [
    "Warfarin",
    "Fluconazole",
    "Aspirin"
]

print("\nPatient Medications:")
print(patient_meds)

# ---------------------------------
# Detect Multi-Hop Risks
# ---------------------------------

interactions = []

for i in range(len(patient_meds)):
    for j in range(i + 1, len(patient_meds)):

        drug1 = patient_meds[i]
        drug2 = patient_meds[j]

        try:

            paths = list(
                nx.all_simple_paths(
                    G,
                    source=drug1,
                    target=drug2,
                    cutoff=3
                )
            )

            for path in paths:

                risk_score = len(path)

                interactions.append({
                    "Drug1": drug1,
                    "Drug2": drug2,
                    "Path": " -> ".join(path),
                    "RiskScore": risk_score
                })

        except:
            pass

# ---------------------------------
# Create Report
# ---------------------------------

interaction_df = pd.DataFrame(interactions)

if not interaction_df.empty:
    interaction_df = interaction_df.sort_values(
        by="RiskScore",
        ascending=False
    )

report_file = "output/drug_interaction_report.csv"
interaction_df.to_csv(report_file, index=False)

# ---------------------------------
# Visualization
# ---------------------------------

plt.figure(figsize=(10, 7))

pos = nx.spring_layout(
    G,
    seed=42
)

nx.draw(
    G,
    pos,
    with_labels=True,
    node_size=2500,
    node_color="lightblue",
    font_size=9
)

graph_file = "output/drug_graph.png"

plt.savefig(graph_file)
plt.close()

# ---------------------------------
# Console Output
# ---------------------------------

print("\n" + "=" * 60)
print("INTERACTION REPORT")
print("=" * 60)

if interaction_df.empty:
    print("No interaction found")
else:
    print(interaction_df)

print("\nFiles Generated")
print("-" * 25)
print(report_file)
print(graph_file)

print("\nExecution Completed Successfully")