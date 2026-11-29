"""A source panel's contribution to a later supernode, shared with the GPU path."""


@fieldwise_init
struct PanelUpdate(ImplicitlyCopyable, Movable):
    var source: Int
    var first: Int
    var split: Int
