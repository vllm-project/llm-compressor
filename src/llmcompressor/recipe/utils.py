import json
import re
from typing import Any

import torch
import yaml
from loguru import logger

from llmcompressor.modifiers import Modifier
from llmcompressor.sentinel import Sentinel


def _load_json_or_yaml_string(content: str) -> dict[str, Any]:
    # try loading as json first, then yaml
    # if both fail, raise a ValueError
    try:
        ret = json.loads(content)
    except json.JSONDecodeError:
        try:
            ret = yaml.safe_load(content)
        except yaml.YAMLError as err:
            raise ValueError(f"Could not parse recipe from string {content}") from err

    if not isinstance(ret, dict):
        raise ValueError(
            f"Could not parse recipe from string {content}. If you meant load from "
            "a file, please make sure that the specified file path exists"
        )
    return ret


def _parse_recipe_from_md(file_path, yaml_str):
    """
    extract YAML front matter from markdown recipe card. Copied from
    llmcompressor.optim.helpers:_load_yaml_str_from_file
    :param file_path: path to recipe file
    :param yaml_str: string read from file_path
    :return: parsed yaml_str with README info removed
    """
    # extract YAML front matter from markdown recipe card
    # adapted from
    # https://github.com/jonbeebe/frontmatter/blob/master/frontmatter
    yaml_delim = r"(?:---|\+\+\+)"
    yaml = r"(.*?)"
    re_pattern = r"^\s*" + yaml_delim + yaml + yaml_delim
    regex = re.compile(re_pattern, re.S | re.M)
    result = regex.search(yaml_str)

    if result:
        yaml_str = result.group(1)
    else:
        # fail if we know whe should have extracted front matter out
        raise RuntimeError(
            "Could not extract YAML front matter from recipe card: {}".format(file_path)
        )
    return yaml_str


def get_yaml_serializable_dict(modifiers: list[Modifier], stage: str) -> dict[str, Any]:
    """
    This function is used to convert a list of modifiers into a dictionary
    where the keys are the group names and the values are the modifiers
    which in turn are dictionaries with the modifier type as the key and
    the modifier args as the value.
    This is needed to conform to our recipe structure during yaml serialization
    where each stage, modifier_groups, and modifiers are represented as
    valid yaml dictionaries.

    Note: a group can hold each modifier type only once, since the type is the
    key of the modifier in the group. When a type repeats within a group, the
    repeated modifier and the ones after it are written to a new numbered group
    (e.g. `default_1_modifiers`), so that no modifier is lost and the order is
    kept when the recipe is loaded again. The `group` of a modifier is not
    written, so on load it is taken from the group name: the modifiers moved to
    `default_1_modifiers` come back with `group="default_1"`.

    :param modifiers: A list of dictionaries where each dictionary
        holds all information about a modifier
    :return: A dictionary where the keys are the group names and the values
        are the modifiers which in turn are dictionaries with the modifier
        type as the key and the modifier args as the value.
    """

    stage_dict = {}
    stage_name = stage + "_stage"
    stage_dict[stage_name] = {}
    group_indices = {}
    for modifier in modifiers:
        group = getattr(modifier, "group", stage) or stage
        index = group_indices.get(group, 0)
        group_name = f"{group}_{index}_modifiers" if index else f"{group}_modifiers"
        modifier_type = modifier.__class__.__name__

        # a repeated type would overwrite the earlier modifier of this group
        while modifier_type in stage_dict[stage_name].get(group_name, {}):
            index += 1
            group_name = f"{group}_{index}_modifiers"
        group_indices[group] = index

        # values are dumped in json mode so that enums and other python objects
        # are written as plain values that `yaml.safe_load` can read back
        skip = set()
        devices = {}
        for key, value in modifier:
            if key.endswith("_") or key == "group" or value is None:
                skip.add(key)
            elif isinstance(value, Sentinel):
                # left out so that the default is resolved again on load
                skip.add(key)
            elif isinstance(value, torch.device):
                # pydantic has no json serializer for torch.device
                devices[key] = str(value)
            elif callable(value):
                logger.warning(
                    f"{modifier_type}.{key} is a callable and cannot be written to "
                    "the recipe, it will use its default value when the recipe is "
                    "loaded again"
                )
                skip.add(key)

        values = modifier.model_dump(mode="json", exclude=skip | devices.keys())
        values.update(devices)
        # keep the order of the modifier fields
        args = {k: values[k] for k, _ in modifier if k in values}

        if group_name not in stage_dict[stage_name]:
            stage_dict[stage_name][group_name] = {}

        stage_dict[stage_name][group_name][modifier_type] = args

    return stage_dict


def filter_dict(obj: dict, target_stage: str | None = None) -> dict:
    """
    Filter a dictionary to only include keys that match the target stage.

    :param obj: The recipe dictionary to filter.
    :param target_stage: The stage to filter by (e.g., 'test_stage').
    :return: A new dictionary containing only the keys that match the target stage.
    """
    if not target_stage:
        return obj
    return {k: v for k, v in obj.items() if k.startswith(target_stage)}


def append_recipe_dict(d1: dict, d2: dict) -> dict:
    """
    Merge two recipe dicts by renaming top-level stage keys to numbered versions.

    If both have the same stage key (e.g. 'test_stage'), the result will contain:
        'test_stage_0', 'test_stage_1', etc.

    Always starts numbering from 0 even for the first occurrence.
    """
    result = dict(d1)
    for key, val in d2.items():
        if key not in result:
            result[key] = val
        else:
            # Stage key conflict — apply suffixes to both entries
            base_key = re.sub(r"_\d+$", "", key)

            # Rename original if not yet renamed
            if key == base_key:
                result[f"{base_key}_0"] = result.pop(key)
                result[f"{base_key}_1"] = val
            else:
                # Key was already suffixed, find next free index
                i = 1
                while f"{base_key}_{i}" in result:
                    i += 1
                result[f"{base_key}_{i}"] = val
    return result
