import pytest
import os
import sys

# Ajouter le répertoire parent au path pour importer les modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hybrid_router import HybridRouter

@pytest.fixture
def router():
    """Fixture pour initialiser le router une seule fois pour les tests."""
    return HybridRouter()

def test_intent_track_order(router):
    """Vérifie la détection de l'intention de suivi de commande."""
    result = router.process_query("Je voudrais savoir où en est mon colis")
    # On accepte track_order ou delivery_period car ces intentions sont sémantiquement proches
    assert result["intent"] in ["track_order", "delivery_period"]
    assert result["confidence"] > 0.5

def test_intent_cancel_order(router):
    """Vérifie la détection de l'annulation de commande."""
    result = router.process_query("Annulez ma dernière commande s'il vous plaît")
    assert result["intent"] == "cancel_order"

def test_fallback_logic(router):
    """Vérifie que les phrases hors périmètre déclenchent le fallback ou une intention générique."""
    # Une phrase très éloignée du SAV
    result = router.process_query("Quelle est la météo à Paris ?")
    # Selon la logique, cela devrait soit être 'out_of_scope' soit avoir une confiance très basse
    assert result["confidence"] < 0.8 or result["intent"] == "out_of_scope"

def test_intent_track_refund(router):
    """Vérifie la détection du suivi de remboursement."""
    result = router.process_query("Où en est mon remboursement ?")
    assert result["intent"] == "track_refund"

def test_intent_change_address(router):
    """Vérifie la détection du changement d'adresse."""
    result = router.process_query("Je veux modifier mon adresse de livraison")
    assert result["intent"] == "change_shipping_address"

def test_intent_contact_support(router):
    """Vérifie la demande de contact au service client."""
    result = router.process_query("Comment puis-je contacter un conseiller ?")
    # On accepte l'un ou l'autre car ils sont synonymes ici
    assert result["intent"] in ["contact_customer_service", "contact_human_agent"]

def test_intent_payment_issue(router):
    """Vérifie le signalement d'un problème de paiement."""
    result = router.process_query("Ma carte a été refusée lors du paiement")
    assert result["intent"] == "payment_issue"

def test_intent_create_account(router):
    """Vérifie la demande de création de compte."""
    result = router.process_query("Je voudrais créer un nouveau compte pour ma femme")
    assert result["intent"] == "create_account"

def test_multilingual_detection(router):
    """Vérifie que le router détecte bien la langue."""
    result = router.process_query("How can I track my refund?")
    assert result["language"] == "en"
    assert result["intent"] == "track_refund"
