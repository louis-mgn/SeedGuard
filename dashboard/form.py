import json
import streamlit as st
import yaml
from dashboard import api

ANY_AGENT = "Any available"


# Fills the form's fields from the uploaded file
def fill_from_yaml(text: str) -> None:
    if st.session_state.get("form_from") == text and "mode" in st.session_state:
        return

    st.session_state["form_from"] = text

    try:
        config = yaml.safe_load(text) or {}
    except yaml.YAMLError as error:
        st.error(f"Could not read the file: {error}")
        st.stop()

    seeds = config.get("seeds") or {}
    fields = {
        "adapter": config.get("adapter"),
        "backbone": config.get("backbone"),
        "mode": config.get("mode", "train"),
        "checkpoint_name": config.get("checkpoint_name") or "",
        "metrics": config.get("metrics") or [],
        "checkpoints": config.get("checkpoints") or [],
        "train_seeds": ", ".join(str(s) for s in seeds.get("train", [])),
        "infer_seeds": ", ".join(str(s) for s in seeds.get("infer", [])),
    }

    for key, value in fields.items():
        if value is None:
            st.session_state.pop(key, None)
        else:
            st.session_state[key] = value

    for key in [key for key in st.session_state if key.startswith("hp_")]:
        del st.session_state[key]

    for name, value in (config.get("hyperparameters") or {}).items():
        st.session_state["hp_" + name] = str(value)


def agent_picker(adapter: str, mode: str) -> tuple[str | None, bool]:
    """The chosen agent (None = any) and whether it is online right now."""
    try:
        agents = api.list_agents()
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    capable = [
        a
        for a in agents
        if adapter in (a["adapters"] or [adapter])
        and (mode != "evaluate" or (a.get("checkpoints") or {}).get(adapter))
    ]
    usable = [a["agent_id"] for a in capable if a["online"]]
    if not usable:
        st.warning("No agent is online, so nothing can run yet.")

    options = list(usable) if mode == "evaluate" else [ANY_AGENT] + usable

    # An agent that is busy with a job stops reporting for a while. In evaluate mode keep it
    # selected (marked offline) instead of silently switching to another agent and losing its
    # checkpoints. A train run does not need that agent, so it is never pinned to an offline one.
    chosen = st.session_state.get("agent_id")
    if (
        mode == "evaluate"
        and chosen not in options
        and chosen in [a["agent_id"] for a in capable]
    ):
        options.append(chosen)
    elif chosen not in options:
        st.session_state.pop("agent_id", None)

    choice = st.selectbox(
        "Agent",
        options,
        key="agent_id",
        format_func=lambda a: a if a in usable or a == ANY_AGENT else f"{a} (offline)",
        help="Checkpoints live on one machine, so an evaluation needs its agent.",
    )
    return (
        None if choice == ANY_AGENT else choice
    ), choice in usable or choice == ANY_AGENT


# Checkpoints an agent reported. While it is offline the API cannot tell, so keep its last list.
def checkpoint_choices(adapter: str, agent_id: str | None, online: bool) -> list[str]:
    remembered = st.session_state.setdefault("known_checkpoints", {})
    if online:
        remembered[(adapter, agent_id)] = api.list_checkpoints(adapter, agent_id)
    return remembered.get((adapter, agent_id), [])


# Builds the form, returns what is in the fields
def config_form() -> dict:
    try:
        adapters = api.list_adapters()
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    values = {}
    with st.container(border=True):
        adapter_col, backbone_col, mode_col = st.columns(3)

        values["adapter"] = adapter_col.selectbox("Adapter", adapters, key="adapter")
        manifest = api.get_adapter(values["adapter"])

        values["backbone"] = backbone_col.selectbox(
            "Backbone", list(manifest["backbones"]), key="backbone"
        )

        values["mode"] = mode_col.selectbox("Mode", ["train", "evaluate"], key="mode")

        values["agent_id"], agent_online = agent_picker(
            values["adapter"], values["mode"]
        )

        values["dataset"] = st.selectbox(
            "Dataset", list(manifest["dataset"]), key="dataset"
        )

        values["metrics"] = st.multiselect(
            "Metrics", list(manifest["valid_metrics"]), key="metrics"
        )

        if values["mode"] == "evaluate":
            values["checkpoints"] = st.multiselect(
                "Checkpoints",
                checkpoint_choices(values["adapter"], values["agent_id"], agent_online),
                key="checkpoints",
            )
        else:
            values["checkpoint_name"] = st.text_input(
                "Checkpoint name (optional)",
                key="checkpoint_name",
                help="Saved as checkpoint_<name>_<train seed>; leave blank to use the content hash.",
            )

        st.markdown("**Seeds**")

        # Only infer when mode not train
        seed_columns = iter(st.columns(2 if values["mode"] == "train" else 1))

        if values["mode"] == "train":
            values["train_seeds"] = next(seed_columns).text_input(
                "Train", key="train_seeds"
            )

        # This is kinda shitty and depends on a specific field of the manifest, should probably make a better check eventually
        infer_matters = bool(manifest["stochastic_sources"]["infer"])

        if not infer_matters:
            st.session_state["infer_seeds"] = ""
        values["infer_seeds"] = next(seed_columns).text_input(
            "Infer",
            key="infer_seeds",
            disabled=not infer_matters,
            placeholder="0",
        )

        values["hyperparameters"] = {}
        allowed = manifest["backbones"][values["backbone"]]["allowed_params"]
        if values["mode"] == "train":
            st.markdown("**Hyperparameters** (empty = adapter default)")
            parameter_names = list(allowed)
        else:
            parameter_names = list(manifest.get("evaluation_params", []))
            if parameter_names:
                st.markdown("**Inference settings** (empty = adapter default)")

        unknown = set(parameter_names) - set(allowed)
        if unknown:
            raise ValueError(
                f"Manifest lists unsupported evaluation parameters: {sorted(unknown)}"
            )

        for column, name in zip(st.columns(3) * len(parameter_names), parameter_names):
            values["hyperparameters"][name] = column.text_input(
                name, key="hp_" + name, placeholder=f"default ({allowed[name]})"
            )

    return values


# Builds the config object from the form
def build_config(values: dict) -> dict:
    hyperparameters = {
        name: json.loads(text)
        for name, text in values.get("hyperparameters", {}).items()
        if text.strip()
    }

    # An empty infer box means seed 0
    seeds = {"infer": json.loads(f"[{values['infer_seeds'].strip() or 0}]")}

    config = {
        "adapter": values["adapter"],
        "backbone": values["backbone"],
        "dataset": values["dataset"],
        "mode": values["mode"],
        "hyperparameters": hyperparameters,
        "seeds": seeds,
        "metrics": values["metrics"],
    }

    if values["mode"] == "train":
        seeds["train"] = json.loads(f"[{values['train_seeds']}]")
        checkpoint_name = values.get("checkpoint_name", "").strip()
        if checkpoint_name:
            config["checkpoint_name"] = checkpoint_name
    else:
        config["checkpoints"] = values["checkpoints"]

    return config
