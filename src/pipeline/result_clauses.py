"""Observable changes and unit expressions preserved from the paper."""
import re

CHANGE = re.compile(r"\b(?P<property>(?:magnetic\s+)?susceptibility\s+(?:drop|peak|kink|anomaly)|antiferromagnetic\s+ordering|(?:weak\s+)?anomaly)"
                    r"\s+(?:at|near|around)\s*(?:around\s+|about\s+|approximately\s+|[~≈∼]\s*)?"
                    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>K)\b", re.I)
from .unit_parser import UNIT
