"""Canonical service normalization and candidate service filtering for RCAEval RE2."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set


# Known application microservices per RCAEval RE2 system.
# Databases, external gateways, message queues, and load generators are excluded
# per Section 3.2 of the manuscript.
SYSTEM_APPLICATION_SERVICES: Dict[str, List[str]] = {
    "re2-ob": [
        "adservice",
        "cartservice",
        "checkoutservice",
        "currencyservice",
        "emailservice",
        "frontend",
        "paymentservice",
        "productcatalogservice",
        "recommendationservice",
        "shippingservice",
    ],
    "re2-ss": [
        "carts",
        "catalogue",
        "front-end",
        "orders",
        "payment",
        "queue-master",
        "shipping",
        "user",
    ],
    "re2-tt": [
        "ts-admin-basic-info-service",
        "ts-admin-order-service",
        "ts-admin-route-service",
        "ts-admin-travel-service",
        "ts-admin-user-service",
        "ts-assurance-service",
        "ts-auth-service",
        "ts-avatar-service",
        "ts-basic-service",
        "ts-cancel-service",
        "ts-config-service",
        "ts-Execute-service".lower(),
        "ts-contacts-service",
        "ts-consign-price-service",
        "ts-consign-service",
        "ts-delivery-service",
        "ts-food-map-service",
        "ts-food-service",
        "ts-inside-payment-service",
        "ts-news-service",
        "ts-notification-service",
        "ts-order-other-service",
        "ts-order-service",
        "ts-payment-service",
        "ts-preserve-other-service",
        "ts-preserve-service",
        "ts-price-service",
        "ts-rebook-service",
        "ts-route-plan-service",
        "ts-route-service",
        "ts-seat-service",
        "ts-security-service",
        "ts-station-food-service",
        "ts-station-service",
        "ts-ticket-office-service",
        "ts-train-food-service",
        "ts-train-service",
        "ts-travel-plan-service",
        "ts-travel-service",
        "ts-travel2-service",
        "ts-user-service",
        "ts-verification-code-service",
        "ts-voucher-service",
    ],
}

INFRA_PATTERNS = (
    "-db",
    "_db",
    "-external",
    "mysql",
    "mongo",
    "redis",
    "rabbitmq",
    "kafka",
    "zookeeper",
    "loadgenerator",
    "load-generator",
    "istio",
    "envoy",
    "jaeger",
    "prometheus",
    "grafana",
    "cadvisor",
    "kube-",
    "coredns",
    "gateway",
    "nginx",
    "ui-dashboard",
)

SERVICE_ALIASES = {
    "frontendservice": "frontend",
}

_POD_HASH_RE = re.compile(r"-[0-9a-f]{7,10}-[a-z0-9]{5}$")
_REPLICA_SUFFIX_RE = re.compile(r"-[0-9]+$")


def normalize_service_name(raw_name: str, system: Optional[str] = None) -> str:
    """Normalize Kubernetes pod/container/metric service identifiers to canonical names."""
    if not raw_name:
        return ""
    s = str(raw_name).strip().lower()
    # Strip namespace or container prefixes like default/frontend or k8s_frontend_...
    if "/" in s:
        s = s.split("/")[-1]
    s = _POD_HASH_RE.sub("", s)
    if s in SERVICE_ALIASES:
        s = SERVICE_ALIASES[s]
    # Match against known system services if slightly suffixed
    if system and system in SYSTEM_APPLICATION_SERVICES:
        known = SYSTEM_APPLICATION_SERVICES[system]
        if s in known:
            return s
        for cand in sorted(known, key=len, reverse=True):
            if s.startswith(cand + "-") or s == cand.replace("-", ""):
                # Avoid mapping carts-db -> carts!
                remainder = s[len(cand) :].lstrip("-_")
                if remainder in ("db", "mysql", "mongo", "mongodb", "redis"):
                    return s
                if _REPLICA_SUFFIX_RE.match("-" + remainder):
                    return cand
    return s


def is_infrastructure_component(service_name: str) -> bool:
    """Return True if the component is a database, external gateway, or infra tool."""
    s = service_name.strip().lower()
    if not s:
        return True
    return any(pat in s for pat in INFRA_PATTERNS)


def resolve_candidate_services(
    system: str,
    observed_services: Iterable[str],
) -> List[str]:
    """Derive canonical candidate application services.

    Includes all application services of the system (even those missing distributed traces)
    while strictly excluding databases, external gateways, and infrastructure components.
    """
    candidates: Set[str] = set()
    if system in SYSTEM_APPLICATION_SERVICES:
        candidates.update(SYSTEM_APPLICATION_SERVICES[system])

    for raw in observed_services:
        norm = normalize_service_name(raw, system=system)
        if norm and not is_infrastructure_component(norm):
            candidates.add(norm)

    return sorted(candidates)
