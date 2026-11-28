"""R21 immutable provenance and structured audit of supplied source materials.

This module audits, but does not execute or integrate, the delivered FIS and C#.
The imported repository is treated as evidence and is never written by this module.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "source_materials"
REPOSITORY = MATERIALS / "VirtualActuator"
FIS_PATH = MATERIALS / "RobotSimulationUpdatedRulesV14.fis"
MANIFEST_PATH = MATERIALS / "manifest.json"
RESULTS = ROOT / "results"
MANIFEST_SCHEMA = "source-material-manifest-v1"
REPOSITORY_URL = "https://github.com/RomanKuzmenko777/VirtualActuator.git"
REPOSITORY_COMMIT = "2c749366a9f94cf1b7c99bef59c6f7c88271a090"
DEFAULT_MD = RESULTS / "source_material_audit.md"
DEFAULT_JSON = RESULTS / "source_material_audit.json"
BUILD_OUTPUT_PARTS = {".git", "bin", "obj", "build", "dist", "out", "artifacts", "debug", "release"}


class SourceAuditError(ValueError):
    """Raised when immutable source material or its manifest fails validation."""


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repo, *args):
    safe = str(repo.resolve()).replace("\\", "/")
    command = ["git", "-c", "safe.directory=" + safe, "-C", str(repo)] + list(args)
    try:
        return subprocess.check_output(command, stderr=subprocess.STDOUT, text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SourceAuditError("cannot inspect supplied repository provenance") from exc


def _tracked_paths(repo=REPOSITORY):
    output = _git(repo, "ls-files", "-z")
    paths = [value for value in output.split("\0") if value]
    paths = [value.replace("\\", "/") for value in paths
             if not any(part.lower() in BUILD_OUTPUT_PARTS for part in value.replace("\\", "/").split("/"))]
    return tuple(sorted(paths))


def build_manifest():
    """Create the canonical manifest from tracked bytes and the pinned clone commit."""
    url = _git(REPOSITORY, "remote", "get-url", "origin")
    commit = _git(REPOSITORY, "rev-parse", "HEAD")
    if url != REPOSITORY_URL or commit != REPOSITORY_COMMIT:
        raise SourceAuditError("VirtualActuator URL/commit differs from the authorized provenance pin")
    if _git(REPOSITORY, "status", "--porcelain"):
        raise SourceAuditError("authorized VirtualActuator checkout is not clean; preserving immutable provenance")
    tracked = []
    for rel in _tracked_paths():
        path = REPOSITORY / Path(rel)
        if not path.is_file():
            raise SourceAuditError("tracked source file is missing: {}".format(rel))
        tracked.append({"path": "source_materials/VirtualActuator/" + rel,
                        "sha256": _sha256(path), "size_bytes": path.stat().st_size})
    if not FIS_PATH.is_file():
        raise SourceAuditError("user-supplied FIS is missing")
    return {
        "schema": MANIFEST_SCHEMA,
        "acquisition": {
            "fis": "user_supplied_file; filename identifies v14; not assumed identical to publication",
            "repository": "user_authorized_clone_at_pinned_commit",
        },
        "fis": {"path": "source_materials/RobotSimulationUpdatedRulesV14.fis",
                "provenance": "user_supplied_source_material; distinguish from published article source",
                "sha256": _sha256(FIS_PATH), "size_bytes": FIS_PATH.stat().st_size},
        "repository": {"url": url, "commit": commit,
                       "provenance": "user_authorized_clone; exact commit pin",
                       "tracked_files": tracked},
    }


def _validate_manifest(manifest_path=MANIFEST_PATH):
    try:
        with Path(manifest_path).open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, ValueError) as exc:
        raise SourceAuditError("cannot read source-material manifest") from exc
    expected = build_manifest()
    if manifest != expected:
        raise SourceAuditError("source-material manifest differs from current exact provenance/files; refusing implicit refresh")
    return manifest


def _parse_fields(section_text):
    fields = {}
    for line in section_text.splitlines():
        if not line.strip() or line.lstrip().startswith("%"):
            continue
        if "=" not in line:
            raise SourceAuditError("malformed FIS field: {}".format(line))
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
            value = value[1:-1]
        fields[key.strip()] = value
    return fields


def parse_fis(text):
    """Decode the delivered Mamdani FIS to ordered variables, MFs, and indexed rules."""
    sections = {}
    current = None
    buffer = []
    for line in text.splitlines():
        match = re.fullmatch(r"\s*\[([^]]+)\]\s*", line)
        if match:
            if current is not None:
                sections[current] = "\n".join(buffer)
            current, buffer = match.group(1), []
        elif current is not None:
            buffer.append(line)
    if current is not None:
        sections[current] = "\n".join(buffer)
    if "System" not in sections or "Rules" not in sections:
        raise SourceAuditError("FIS must contain System and Rules sections")
    system = _parse_fields(sections["System"])
    expected_system = {"Name", "Type", "Version", "NumInputs", "NumOutputs", "NumRules",
                       "AndMethod", "OrMethod", "ImpMethod", "AggMethod", "DefuzzMethod"}
    if set(system) != expected_system:
        raise SourceAuditError("FIS System section has unexpected schema")
    variables = []
    for kind, count in (("Input", int(system["NumInputs"])), ("Output", int(system["NumOutputs"]))):
        for index in range(1, count + 1):
            section = "{}{}".format(kind, index)
            if section not in sections:
                raise SourceAuditError("FIS missing section {}".format(section))
            fields = _parse_fields(sections[section])
            range_values = [float(v) for v in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", fields["Range"])]
            if set(fields) != {"Name", "Range", "NumMFs"} | {
                "MF{}".format(i) for i in range(1, int(fields["NumMFs"]) + 1)
            } or len(range_values) != 2:
                raise SourceAuditError("FIS {} has malformed range/MF schema".format(section))
            memberships = []
            for mf_i in range(1, int(fields["NumMFs"]) + 1):
                mf_match = re.fullmatch(r"'([^']+)':'([^']+)'\s*,\s*\[([^]]+)\]", fields["MF{}".format(mf_i)])
                if not mf_match:
                    raise SourceAuditError("FIS {} MF{} is malformed".format(section, mf_i))
                params = [float(value) for value in mf_match.group(3).split()]
                expected_count = 3 if mf_match.group(2) == "trimf" else 4 if mf_match.group(2) == "trapmf" else -1
                if len(params) != expected_count:
                    raise SourceAuditError("FIS membership type/parameter count invalid")
                memberships.append({"index": mf_i, "name": mf_match.group(1),
                                    "type": mf_match.group(2), "parameters": params})
            variables.append({"kind": kind.lower(), "index": index, "name": fields["Name"],
                              "range": range_values, "memberships": memberships})
    inputs = [item for item in variables if item["kind"] == "input"]
    outputs = [item for item in variables if item["kind"] == "output"]
    rules = []
    for line in sections["Rules"].splitlines():
        if not line.strip():
            continue
        rule_match = re.fullmatch(r"\s*([\d\s-]+),\s*(\d+)\s*\(([^)]+)\)\s*:\s*(\d+)\s*", line)
        if not rule_match:
            raise SourceAuditError("malformed FIS rule: {}".format(line))
        antecedent_indices = [int(value) for value in rule_match.group(1).split()]
        output_index, weight, connection = int(rule_match.group(2)), float(rule_match.group(3)), int(rule_match.group(4))
        if len(antecedent_indices) != len(inputs) or not 1 <= output_index <= len(outputs[0]["memberships"]):
            raise SourceAuditError("FIS rule index count/outcome out of bounds")
        antecedents = []
        for inp, mf_index in zip(inputs, antecedent_indices):
            if mf_index == 0:
                antecedents.append(None)
            elif 1 <= mf_index <= len(inp["memberships"]):
                antecedents.append(inp["memberships"][mf_index - 1]["name"])
            else:
                raise SourceAuditError("FIS antecedent MF index out of bounds")
        rules.append({"index": len(rules) + 1, "antecedent_mf_indices": antecedent_indices,
                      "antecedents": antecedents, "consequent_mf_index": output_index,
                      "consequent": outputs[0]["memberships"][output_index - 1]["name"],
                      "weight": weight, "connection": "AND" if connection == 1 else "OR" if connection == 2 else "INVALID"})
    if len(rules) != int(system["NumRules"]):
        raise SourceAuditError("FIS NumRules differs from decoded rule count")
    return {"system": system, "inputs": inputs, "outputs": outputs, "rules": rules}


def _compact_ws(text):
    return re.sub(r"\s+", " ", text)


def _extract_probability_law(roulette):
    """Extract and validate the active ConvertToProbabilityArray implementation."""
    method_match = re.search(r"(?m)^\s*static double\[\] ConvertToProbabilityArray\(double\[\] arr\)", roulette)
    if method_match is None:
        raise SourceAuditError("active C# probability conversion method is missing")
    start = method_match.start()
    body_start = roulette.find("{", start)
    depth, body_end = 0, None
    for index in range(body_start, len(roulette)):
        if roulette[index] == "{":
            depth += 1
        elif roulette[index] == "}":
            depth -= 1
            if depth == 0:
                body_end = index
                break
    if body_end is None:
        raise SourceAuditError("active C# probability method has unbalanced braces")
    body = roulette[body_start + 1:body_end]
    constants = re.findall(r"double\s+(k_cf|k_p)\s*=\s*(-?(?:\d+(?:\.\d*)?|\.\d+))\s*;", body)
    constant_map = {key: float(value) for key, value in constants}
    if constant_map != {"k_cf": -0.75, "k_p": 0.25}:
        raise SourceAuditError("C# probability breakpoints/constants differ from source oracle")
    branches = re.findall(
        r"(?:if|else\s+if)\s*\((.*?)\)\s*\{\s*probabilityArray\[i\]\s*=\s*(.*?);",
        body, re.S,
    )
    compact = [(_compact_ws(condition), _compact_ws(expression)) for condition, expression in branches]
    expected = [
        ("cf >= -1.0 && cf <= k_cf", "0.0"),
        ("cf > k_cf && cf < 0.0", "(k_p / Math.Abs(k_cf)) * (Math.Abs(k_cf) + cf)"),
        ("cf >= 0.0 && cf <= 1.0", "k_p + (1 - k_p) * cf"),
    ]
    if compact != expected:
        raise SourceAuditError("active C# probability branches differ from audited piecewise law")
    return {
        "breakpoints": {"lower": -1.0, "negative_knot": constant_map["k_cf"], "zero": 0.0, "upper": 1.0},
        "parameters": constant_map,
        "branches_source_order": [{"condition": condition, "assignment": expression} for condition, expression in compact],
        "simplified_equation": "p=0 for -1<=cf<=-0.75; p=(cf+0.75)/3 for -0.75<cf<0; p=0.25+0.75*cf for 0<=cf<=1",
    }


def _audit_csharp():
    def read(relative):
        return (REPOSITORY / relative).read_text(encoding="utf-8-sig")

    actuator = read("ElementaryActuator.cs")
    roulette = read("Roulette.cs")
    wrapper = read("VirtualActuator.cs")
    main = read("Program.cs")
    experiments = read("Experiments/ExperimentsSets.cs")
    converter = read("ConverterProject/Converter.cs")
    results = read("ExpResults/Exp1.txt")
    n1 = int(re.search(r"public const int n1\s*=\s*(\d+)", actuator).group(1))
    n2 = int(re.search(r"public const int n2\s*=\s*(\d+)", actuator).group(1))
    actuator_count = int(re.search(r"int actuatorCount\s*=\s*(\d+)", wrapper).group(1))
    bubble_default = int(re.search(r"Execute\(int bubbleAmount\s*=\s*(\d+)\)", wrapper).group(1))
    rng = re.search(r"static Random rnd = new Random\((.*?)\);", roulette).group(1)
    active_experiment = re.search(r"ExperimentsSets\.(\w+)\(\);", main).group(1)
    executed_sets = []
    for match in re.finditer(
        r"var firstPart(\d+)\s*=\s*Enumerable\.Repeat\(alpha,\s*(\d+)\).*?"
        r"var secondPart\1\s*=\s*Enumerable\.Repeat\(-1\.0,\s*(\d+)\).*?"
        r"new VirtualActuator\(firstPart\1\.Concat\(secondPart\1\)\.ToList\(\)\)\.Execute\((\d+)\)",
        experiments, re.S,
    ):
        number, positives, negatives, bubbles = map(int, match.groups())
        executed_sets.append({"experiment": number, "initial_cf": 1.0, "positive_samples": positives,
                              "negative_samples": negatives, "total_samples": positives + negatives,
                              "bubbles": bubbles})
    if n1 != 2 or n2 != 3 or actuator_count != 1 or bubble_default != 10:
        raise SourceAuditError("C# actuator constants differ from pinned source facts")
    if "Guid.NewGuid().GetHashCode()" not in rng or "rnd.NextDouble()" not in roulette or "rndValue <= probabilityArray[i]" not in roulette:
        raise SourceAuditError("C# RNG source semantics differ from audited source facts")
    probability_law = _extract_probability_law(roulette)
    formulae = {
        "mu_to_cf": "2 * arr[i] - 1" in _compact_ws(converter),
        "cf_to_mu": "(arr[i] + 1) / 2" in _compact_ws(converter),
        "roulette_piecewise": len(probability_law["branches_source_order"]) == 3,
    }
    if not all(formulae.values()):
        raise SourceAuditError("C# converter/probability formulas changed")
    result_rows = [line for line in results.splitlines() if re.match(r"^\s*\d+\s*\|", line)]
    result_fields = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in result_rows]
    if len(result_fields) != 100 or any(len(row) != 11 for row in result_fields):
        raise SourceAuditError("Exp1 result data shape differs from observed 100x10 table")
    result_cells = [[int(value) for value in row[1:]] for row in result_fields]
    header_rows = [line for line in results.splitlines() if re.match(r"^\s*\|\s*[-+]?\d+(?:\.\d+)?\s*\|", line)]
    if not header_rows:
        raise SourceAuditError("Exp1 data confidence header row is missing")
    result_confidences = [float(cell.strip()) for cell in header_rows[0].strip().strip("|").split("|")]
    if len(result_confidences) != 10:
        raise SourceAuditError("Exp1 confidence header must have ten columns")
    maximum_a_count = max(max(row) for row in result_cells)
    active_set_max_a_bound = actuator_count * max(case["bubbles"] for case in executed_sets)
    default_execute_max_a_bound = actuator_count * bubble_default
    commented_custom = bool(re.search(r"(?m)^\s*//\s*public static void StaticCustomExperiment", main))
    commented_default_execute = commented_custom and "new VirtualActuator(numCount, va_1_cf).Execute();" in main
    if not commented_default_execute or maximum_a_count != 61 or maximum_a_count <= default_execute_max_a_bound:
        raise SourceAuditError("Exp1 maximum or legacy StaticCustomExperiment bound differs from the source audit finding")
    source_code = "\n".join(read(path) for path in _tracked_paths() if path.lower().endswith((".cs", ".csproj", ".sln")))
    has_fis_reference = bool(re.search(r"\.fis|RobotSimulationUpdatedRules", source_code, re.I))
    if has_fis_reference:
        raise SourceAuditError("FIS reference found in C# repository; nonintegration finding must be reviewed")
    return {
        "actuator": {"states": ["PE", "P", "A"], "n1": n1, "n2": n2,
                     "transitions": [
                         "PE: alpha>0 resets Ip/Ia and enters P; alpha<=0 holds PE.",
                         "P: at call entry Ip==n1, reset Ip, set Ia=n2, enter A before examining alpha; otherwise alpha<0 decrements Ip, alpha>0 increments Ip, and a negative Ip causes reset to PE on the later Ip<0 branch.",
                         "A: at call entry Ia<0 resets counters and enters PE; alpha<0 decrements Ia; alpha>0 assigns Ia=n2 (does not increment); alpha==0 holds counters/state.",
                         "Counters are checked at call entry, so transitions occur on a subsequent input after reaching thresholds.",
                     ], "source": "source_materials/VirtualActuator/ElementaryActuator.cs"},
        "wrapper": {"actuator_count": actuator_count, "commented_label": "Red Triangle",
                    "default_bubbles": bubble_default,
                    "reset_scope": "bubbleComputation constructs a fresh ElementaryActuator list; Execute calls it once per bubble.",
                    "row_summaries": "bubbleComputation PE/P/A totals are overwritten on each input row and returned from final row; per-row totals are retained and summed by Execute.",
                    "source": "source_materials/VirtualActuator/VirtualActuator.cs"},
        "probability": {"source_expression": probability_law["simplified_equation"],
                        "breakpoints": probability_law["breakpoints"],
                        "parameters": probability_law["parameters"],
                        "branches_source_order": probability_law["branches_source_order"],
                        "rng_initializer": rng, "draw": "Random.NextDouble(); +1 iff draw <= p, otherwise -1",
                        "seed_policy": "per-process static Random seeded from Guid.NewGuid().GetHashCode(); no reproducible user seed",
                        "source": "source_materials/VirtualActuator/Roulette.cs"},
        "converter": {"formulas": {"mu_to_cf": "cf=2*mu-1", "cf_to_mu": "mu=(cf+1)/2",
                                     "aggregate_same_sign": "cf1+cf2", "aggregate_opposite_or_zero_sign": "(cf1+cf2)/(1-min(abs(cf1),abs(cf2)))",
                                     "aggregate_final": "left-fold pairwise then clamp to [-1,1]"},
                       "source": "source_materials/VirtualActuator/ConverterProject/Converter.cs"},
        "experiment": {"active_entrypoint": active_experiment, "sets": executed_sets,
                       "source": "source_materials/VirtualActuator/Experiments/ExperimentsSets.cs"},
        "observed_results": {"path": "source_materials/VirtualActuator/ExpResults/Exp1.txt",
                             "data_rows": len(result_cells), "columns_per_row": len(result_cells[0]),
                             "confidence_columns": result_confidences, "counts_by_row": result_cells,
                             "maximum_a_count": maximum_a_count,
                             "current_active_set_max_a_bound": active_set_max_a_bound,
                             "default_execute_max_a_bound": default_execute_max_a_bound,
                             "commented_static_custom_experiment_present": commented_custom,
                             "commented_static_custom_uses_default_execute": commented_default_execute,
                             "generatable_by_current_active_six_set2_experiments": maximum_a_count <= active_set_max_a_bound,
                             "generatable_by_commented_default_bubble_custom_experiment": maximum_a_count <= default_execute_max_a_bound,
                             "provenance_finding": "demonstrably incompatible with current active six Set2 sets and the commented default-bubble StaticCustomExperiment; source provenance/configuration or code version is demonstrably different, not merely undocumented",
                             "header_notes": "10 VA columns; values are listed as A-only comparison counts, but no seed/parameter/run provenance is embedded in this result text."},
        "fis_integration": {"integrated": False,
                            "basis": "The cloned C# project files do not reference/parse the separately supplied .fis; the active Program calls a C# experiment set using CF sequences.",
                            "source_files": ["source_materials/VirtualActuator/Program.cs", "source_materials/VirtualActuator/VirtualActuator.csproj"]},
    }


def _build_audit(manifest):
    fis_text = FIS_PATH.read_text(encoding="utf-8-sig")
    fis = parse_fis(fis_text)
    csharp = _audit_csharp()
    return {
        "schema": "source-material-audit-v1",
        "provenance": {
            "manifest": "source_materials/manifest.json",
            "fis_identity": "user-supplied RobotSimulationUpdatedRulesV14.fis; not treated as publication-original without independent source confirmation",
            "fis_sha256": manifest["fis"]["sha256"],
            "fis_size_bytes": manifest["fis"]["size_bytes"],
            "repository_url": manifest["repository"]["url"],
            "repository_commit": manifest["repository"]["commit"],
            "tracked_file_count": len(manifest["repository"]["tracked_files"]),
        },
        "fis": fis,
        "csharp": csharp,
        "environment": {"dotnet_available": shutil.which("dotnet") is not None,
                         "build_status": "NOT_RUN_DOTNET_UNAVAILABLE" if shutil.which("dotnet") is None else "NOT_RUN",
                         "limitation": "No C# build/runtime validation is claimed."},
        "R20_gate_history": {
            "historical_R20_source_exact_article_gate": "CLOSED/NO-GO",
            "current_objective": "SUPERSEDED_BY_R21_ENGINEERING_RECONSTRUCTION_FROM_USER_SUPPLIED_SOURCE_MATERIALS",
            "limitation": "This supersedes the active objective only; it does not establish publication-exact identity or authorize R22, plant integration, closed-loop work, or experiments.",
        },
        "engineering_gaps": [
            "Establish whether the supplied FIS v14 is the authoritative publication revision and obtain article/source revision lineage.",
            "Resolve source-input processing order and complete the FIS-to-R04/R05/R17 execution bridge.",
            "Determine intended relationship between fuzzy activation alpha, CF transform, and the separately implemented Roulette probability curve.",
            "Clarify virtual actuator state semantics where comments/diagram and branch order are ambiguous, especially threshold call timing and return from P when Ip becomes negative.",
            "Identify the different source configuration/code version that generated ExpResults/Exp1.txt; its maximum A count exceeds both the current active Set2 bound (1) and commented default-bubble StaticCustomExperiment bound (10).",
            "Validate C# build and runtime behavior when dotnet is available; no build claim was made here.",
            "No plant/robot integration, closed-loop run, comparative experiment, or R22 work is authorized by this audit task.",
        ],
    }


def audit_source_materials(manifest_path=MANIFEST_PATH):
    manifest = _validate_manifest(manifest_path)
    return manifest, _build_audit(manifest)


def render_markdown(audit):
    lines = ["# R21 source-material audit", "",
             "This report audits the user-supplied FIS and pinned C# repository as evidence. The FIS is labeled v14 and is not assumed identical to a published article revision.", "",
             "## Provenance", "",
             "- Repository: `{}` at `{}`.".format(audit["provenance"]["repository_url"], audit["provenance"]["repository_commit"]),
             "- Tracked repository files hashed: {}.".format(audit["provenance"]["tracked_file_count"]),
             "- FIS provenance: user-supplied; SHA-256 `{}`; size {} bytes.".format(
                 audit["provenance"]["fis_sha256"], audit["provenance"]["fis_size_bytes"]), "",
             "## R20 gate history", "",
             "- Historical article/source-exact gate: **{}**.".format(audit["R20_gate_history"]["historical_R20_source_exact_article_gate"]),
             "- Active objective: **{}**.".format(audit["R20_gate_history"]["current_objective"]),
             "- {}".format(audit["R20_gate_history"]["limitation"]), "",
             "## FIS facts", "",
             "- System: `{}`; type {}; {} inputs, {} output, {} rules; AND {}, OR {}, implication {}, aggregation {}, defuzzification {}.".format(
                 audit["fis"]["system"]["Name"], audit["fis"]["system"]["Type"], audit["fis"]["system"]["NumInputs"],
                 audit["fis"]["system"]["NumOutputs"], audit["fis"]["system"]["NumRules"], audit["fis"]["system"]["AndMethod"],
                 audit["fis"]["system"]["OrMethod"], audit["fis"]["system"]["ImpMethod"], audit["fis"]["system"]["AggMethod"],
                 audit["fis"]["system"]["DefuzzMethod"]), ""]
    for variable in audit["fis"]["inputs"] + audit["fis"]["outputs"]:
        lines.append("### {}{} — {} range {}".format(variable["kind"].title(), variable["index"], variable["name"], variable["range"]))
        lines.append("")
        for mf in variable["memberships"]:
            lines.append("- MF{} `{}`: {} {}".format(mf["index"], mf["name"], mf["type"], mf["parameters"]))
        lines.append("")
    lines.extend(("### Decoded rules", "", "| Rule | Speed | Angle | Acceleration | Output | Weight | Connective |", "|---:|---|---|---|---|---:|---|"))
    for rule in audit["fis"]["rules"]:
        antecedents = [value if value is not None else "don't care" for value in rule["antecedents"]]
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(rule["index"], *antecedents, rule["consequent"], rule["weight"], rule["connection"]))
    csharp = audit["csharp"]
    lines.extend(["", "## VirtualActuator C# source facts", "",
                  "- State machine: PE/P/A; `n1={}`, `n2={}`. Branch order and counter reset details are represented exactly in the JSON transition list.".format(csharp["actuator"]["n1"], csharp["actuator"]["n2"]),
                  "- PE transition: {}".format(csharp["actuator"]["transitions"][0]),
                  "- P transition: {}".format(csharp["actuator"]["transitions"][1]),
                  "- A transition: {}".format(csharp["actuator"]["transitions"][2]),
                  "- Timing: {}".format(csharp["actuator"]["transitions"][3]),
                  "- Roulette confidence-to-probability: `{}`.".format(csharp["probability"]["source_expression"]),
                  "- RNG: {}; decision is {}.".format(csharp["probability"]["seed_policy"], csharp["probability"]["draw"]),
                  "- Wrapper: actuatorCount={}, default bubbles={}, reset semantics: {}".format(csharp["wrapper"]["actuator_count"], csharp["wrapper"]["default_bubbles"], csharp["wrapper"]["reset_scope"]),
                  "- Converters: `{}`; `{}`; same-sign CF combination `{}`; opposite/zero-sign combination `{}`; then `{}`.".format(
                      csharp["converter"]["formulas"]["mu_to_cf"], csharp["converter"]["formulas"]["cf_to_mu"],
                      csharp["converter"]["formulas"]["aggregate_same_sign"], csharp["converter"]["formulas"]["aggregate_opposite_or_zero_sign"],
                      csharp["converter"]["formulas"]["aggregate_final"]),
                  "- Active program entrypoint: `{}`.".format(csharp["experiment"]["active_entrypoint"]),
                  "", "| Set | CF=+1.0 repetitions | CF=-1.0 repetitions | Total | bubbles |", "|---:|---:|---:|---:|---:|",
                  *["| {experiment} | {positive_samples} | {negative_samples} | {total_samples} | {bubbles} |".format(**item)
                    for item in csharp["experiment"]["sets"]],
                  "", "- Exp1 observed result data: {} rows × {} columns; provenance caveat: {}".format(
                      csharp["observed_results"]["data_rows"], csharp["observed_results"]["columns_per_row"],
                      csharp["observed_results"]["header_notes"]),
                  "- Exp1 maximum A count is {}. Current active Set2 calls `Execute(1)` with actuatorCount={}, so per-row A is bounded by {}; the commented `StaticCustomExperiment` uses default `Execute({})`, bounding A by {}. Therefore Exp1 is incompatible with both configurations; its source provenance/configuration or code version is demonstrably different, not merely undocumented.".format(
                      csharp["observed_results"]["maximum_a_count"], csharp["wrapper"]["actuator_count"],
                      csharp["observed_results"]["current_active_set_max_a_bound"], csharp["wrapper"]["default_bubbles"],
                      csharp["observed_results"]["default_execute_max_a_bound"]),
                  "- Exp1 columns by CF: `{}`.".format(", ".join(str(value) for value in csharp["observed_results"]["confidence_columns"])),
                  "", "### Exp1 raw A-count rows", "",
                  "| Row | " + " | ".join("VA{}".format(index) for index in range(1, 11)) + " |",
                  "|---:|" + "---:|" * 10,
                  *["| {} | {} |".format(index, " | ".join(str(value) for value in row))
                    for index, row in enumerate(csharp["observed_results"]["counts_by_row"], 1)],
                  "", "The imported text reports only A counts; no stochastic seed/run provenance is embedded.",
                  "- FIS integrated by the C# project: **No**. {}".format(csharp["fis_integration"]["basis"]), "",
                  "## Environment and engineering gaps", "",
                  "- dotnet available: {}; C# build status: **{}**.".format(audit["environment"]["dotnet_available"], audit["environment"]["build_status"]),
                  "- {}".format(audit["environment"]["limitation"]), ""])
    lines.extend("- " + gap for gap in audit["engineering_gaps"])
    lines.extend(("", "Imported FIS/repository files were not modified; the manifest was added alongside them. This audit does not start plant work, closed-loop experiments, or R22.", ""))
    return "\n".join(lines)


def _write_json(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _write_manifest(path=MANIFEST_PATH):
    path = Path(path)
    candidate = build_manifest()
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as stream:
                existing = json.load(stream)
        except (OSError, ValueError) as exc:
            raise SourceAuditError("existing manifest is malformed; refusing overwrite") from exc
        if existing != candidate:
            raise SourceAuditError("existing manifest differs; immutable provenance will not be overwritten")
        return path
    _write_json(path, candidate)
    return path


def generate_audit_artifacts(output_dir=RESULTS, manifest_path=MANIFEST_PATH):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, audit = audit_source_materials(manifest_path)
    md_path = output_dir / "source_material_audit.md"
    json_path = output_dir / "source_material_audit.json"
    with md_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(render_markdown(audit))
    _write_json(json_path, audit)
    return md_path, json_path, manifest, audit


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--write-manifest"]:
        _write_manifest()
    else:
        generate_audit_artifacts()
