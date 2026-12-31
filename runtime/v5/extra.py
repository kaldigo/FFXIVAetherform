from body_inputs import selected


def bindings(e, names):
    return dict(parents=selected().get("equipmentParents", {}))
