{{ name | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :show-inheritance:

{% set public = methods | reject("eq", "__init__") | reject("in", str_methods) | list %}
{% if public %}
.. rubric:: {{ _("Methods") }}

.. autosummary::
   :toctree:
   :nosignatures:
{% for item in public %}
   ~{{ name }}.{{ item }}
{%- endfor %}
{% endif %}

{% set candidates = attributes | reject("in", str_methods) | list %}
{% set remaining = remaining_attributes(module, objname, candidates) %}
{% if remaining %}
.. rubric:: {{ _("Other attributes") }}

.. autosummary::
   :toctree:
   :nosignatures:
{% for item in remaining %}
   ~{{ name }}.{{ item }}
{%- endfor %}
{% endif %}

{% if module + "." + objname in gallery_backreferences %}
.. minigallery:: {{ module }}.{{ objname }}
   :add-heading: Examples using ``{{ objname }}``
{% endif %}
