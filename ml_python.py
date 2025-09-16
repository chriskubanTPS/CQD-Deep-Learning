import os, glob, json, datetime, csv
import datetime
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import onnx
from onnx import checker, shape_inference
import json
import onnxruntime as ort

# ----------run_training :
#     Entraîne un ResNet18 (ImageFolder) et sauvegarde le modèle.
#     Écrit la progression en temps réel dans progress_path si fourni.
#     Retourne (model_path | None, rapport_str).

# ----------verify_model :     
#    Vérifie un modèle ResNet sur un dataset de vérification.
#    Écrit la progression dans progress_path si fourni.
#    Retourne (accuracy en %, rapport_str).


# ---------convert_to_onnx : 
#     Convertit un modèle PyTorch (.pth) en ONNX avec fichier JSON des labels.
#     Écrit la progression en temps réel dans progress_path si fourni.
#     Retourne (onnx_path | None, labels_path | None, rapport_str).

# ---------parity_check : 
# Compare un modèle PyTorch (.pth) et ONNX (.onnx) sur un jeu de vérification.
# Écrit la progression dans progress_path s'il est fourni.
# Retourne (report_txt | None, divergences_csv | None, metrics_dict, rapport_str).


def helloworlds():
    return("Hello")

def run_training(
    data_dir: str,
    model_dir: str,
    batch_size: int = 16,
    epochs: int = 100,
    num_classes: int = 2,
    image_size: int = 224,
    learning_rate: float = 1e-4,
    model_name: Optional[str] = None,
    log_interval: int = 20,
    progress_path: Optional[str] = None,  # <-- chemin du fichier log (recommandé)
    report_output_path: Optional[str] = None  # <-- nouveau : fichier pour sauvegarder le rapport
) -> Optional[str]:
    """
    Entraîne un modèle ResNet18 et retourne le chemin du modèle sauvegardé.
    
    Returns:
        str: Chemin du modèle sauvegardé si succès
        None: En cas d'erreur
    
    Le rapport détaillé est écrit dans report_output_path si fourni.
    """

    # -------- utilitaires --------
    report_lines = []

    def _emit(msg: str):
        # 1) log fichier (ouvert/fermé à chaque message pour éviter les verrous côté WinDev)
        if progress_path:
            try:
                log_dir = os.path.dirname(progress_path)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                with open(progress_path, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            except Exception:
                # ne bloque pas l'entraînement si le log échoue
                pass
        # 2) garder pour le rapport final
        report_lines.append(msg)

    def _save_report():
        """Sauvegarde le rapport final si un chemin est fourni"""
        if report_output_path:
            try:
                report_dir = os.path.dirname(report_output_path)
                if report_dir:
                    os.makedirs(report_dir, exist_ok=True)
                with open(report_output_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(report_lines))
            except Exception:
                pass  # ignore les erreurs de sauvegarde du rapport

    def ok(m: str) -> str: return f"OK : {m}"
    def err(m: str) -> str: return f"ERREUR : {m}"

    # -------- initialiser/vider le log --------
    if progress_path:
        try:
            log_dir = os.path.dirname(progress_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            # on tronque le fichier pour un nouveau run
            with open(progress_path, "w", encoding="utf-8") as f:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"# Log entraînement — démarré le {ts}\n")
        except Exception:
            # on ignore les erreurs de log
            pass

    # -------- Device --------
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _emit(ok(f"Périphérique sélectionné : {device.type}"))
    except Exception as e:
        _emit(err(f"Détection du périphérique échouée : {e}"))
        _save_report()
        return None

    # -------- Transforms --------
    try:
        tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        _emit(ok(f"Transforms créés (taille={image_size})"))
    except Exception as e:
        _emit(err(f"Création des transforms échouée : {e}"))
        _save_report()
        return None

    # -------- Dataset --------
    try:
        dataset = datasets.ImageFolder(data_dir, transform=tfm)
        if len(dataset) == 0:
            _emit(err(f"Aucune image trouvée dans '{data_dir}'"))
            _save_report()
            return None
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        classes = list(dataset.class_to_idx.keys())
        _emit(ok(f"Données chargées ({len(dataset)} images, classes={classes}, batch={batch_size})"))
    except Exception as e:
        _emit(err(f"Chargement des données échoué : {e}"))
        _save_report()
        return None

    # -------- Modèle --------
    try:
        try:
            weights = models.ResNet18_Weights.DEFAULT  # torchvision récents
            model = models.resnet18(weights=weights)
        except Exception:
            model = models.resnet18(pretrained=True)   # fallback anciens
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        model = model.to(device)
        _emit(ok(f"Modèle ResNet18 prêt (num_classes={num_classes})"))
    except Exception as e:
        _emit(err(f"Construction du modèle échouée : {e}"))
        _save_report()
        return None

    # -------- Entraînement --------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    _emit("🚀 Début de l'entraînement ResNet...")

    try:
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            _emit(f"— Début époque {epoch+1}/{epochs}")
            for i, (images, labels) in enumerate(loader, start=1):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())

                if log_interval > 0 and i % log_interval == 0:
                    _emit(f"   · itération {i} — perte moyenne: {running_loss / i:.4f}")

            _emit(ok(f"Époque {epoch+1}/{epochs} — Perte cumulée : {running_loss:.4f}"))
        _emit(ok("Entraînement terminé avec succès"))
    except Exception as e:
        _emit(err(f"Erreur pendant l'entraînement : {e}"))
        _save_report()
        return None

    # -------- Sauvegarde --------
    try:
        os.makedirs(model_dir, exist_ok=True)
        if model_name is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            model_name = f"resnet_{ts}.pth"
        model_path = os.path.join(model_dir, model_name)
        torch.save(model.state_dict(), model_path)
        _emit(ok(f"Modèle sauvegardé sous : {model_path}"))
        _save_report()
        return model_path
    except Exception as e:
        _emit(err(f"Sauvegarde échouée : {e}"))
        _save_report()
        return None

def verify_model(
    verif_dir: str,
    model_path: str,
    batch_size: int = 16,
    image_size: int = 224,
    num_classes: int = 2,
    progress_path: Optional[str] = None
) -> str:
    """
    Retourne une chaîne formatée avec toutes les informations :
    Format : "STATUS|ACCURACY|REPORT"
    - STATUS : "SUCCESS" ou "ERROR"
    - ACCURACY : valeur numérique (ex: "87.45") ou "NONE"
    - REPORT : rapport complet (peut contenir des \n)
    
    Exemple de retour :
    "SUCCESS|87.45|OK : Transforms créés...\nOK : Modèle chargé...\nOK : ✅ Précision : 87.45%"
    """
    
    # -------- utilitaires --------
    report_lines = []
    
    def _emit(msg: str):
        # log fichier temps réel
        if progress_path:
            try:
                log_dir = os.path.dirname(progress_path)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                with open(progress_path, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            except Exception:
                pass
        report_lines.append(msg)
    
    def ok(m: str) -> str: 
        return f"OK : {m}"
    
    def err(m: str) -> str: 
        return f"ERREUR : {m}"
    
    def format_result(status: str, accuracy: str, report: str) -> str:
        return f"{status}|{accuracy}|{report}"
    
    # -------- init log --------
    if progress_path:
        try:
            log_dir = os.path.dirname(progress_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            with open(progress_path, "w", encoding="utf-8") as f:
                f.write("# Début de la vérification du modèle\n")
        except Exception:
            pass
    
    # -------- transforms --------
    try:
        tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        _emit(ok(f"Transforms créés (taille={image_size})"))
    except Exception as e:
        _emit(err(f"Erreur création transforms : {e}"))
        return format_result("ERROR", "NONE", "\n".join(report_lines))
    
    # -------- dataset --------
    try:
        dataset = datasets.ImageFolder(verif_dir, transform=tfm)
        if len(dataset) == 0:
            _emit(err(f"Aucune image trouvée dans '{verif_dir}'"))
            return format_result("ERROR", "NONE", "\n".join(report_lines))
        
        dataloader = DataLoader(dataset, batch_size=batch_size)
        _emit(ok(f"Données de vérification chargées ({len(dataset)} images, batch={batch_size})"))
    except Exception as e:
        _emit(err(f"Erreur chargement dataset : {e}"))
        return format_result("ERROR", "NONE", "\n".join(report_lines))
    
    # -------- modèle --------
    try:
        try:
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
        except Exception:
            model = models.resnet18(pretrained=True)
        
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
        model.eval()
        _emit(ok(f"Modèle chargé depuis {model_path}"))
    except Exception as e:
        _emit(err(f"Erreur chargement modèle : {e}"))
        return format_result("ERROR", "NONE", "\n".join(report_lines))
    
    # -------- évaluation --------
    correct, total = 0, 0
    try:
        with torch.no_grad():
            for i, (images, labels) in enumerate(dataloader, start=1):
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                if i % 10 == 0:
                    _emit(f"   · batch {i} traité ({total} images)")
        
        accuracy = 100.0 * correct / total if total > 0 else 0.0
        _emit(ok(f"✅ Précision sur le jeu de vérification : {accuracy:.2f}%"))
        return format_result("SUCCESS", f"{accuracy:.2f}", "\n".join(report_lines))
        
    except Exception as e:
        _emit(err(f"Erreur évaluation : {e}"))
        return format_result("ERROR", "NONE", "\n".join(report_lines))

def convert_to_onnx(
    model_pth: str,
    data_dir: str,
    out_dir: str,
    img_size: int = 224,
    opset: int = 12,
    progress_path: Optional[str] = None
) -> str:
    """
    Retourne une chaîne formatée avec toutes les informations :
    Format : "STATUS|ONNX_PATH|LABELS_PATH|REPORT"
    - STATUS : "SUCCESS" ou "ERROR"
    - ONNX_PATH : chemin vers le fichier .onnx créé ou "NONE"
    - LABELS_PATH : chemin vers le fichier .json créé ou "NONE"
    - REPORT : rapport complet (peut contenir des \n)
    
    Exemple de retour :
    "SUCCESS|C:/output/resnet_20250913_1430.onnx|C:/output/labels_20250913_1430.json|OK : Dossier pret...\nOK : Conversion terminee"
    """

    # -------- utilitaires --------
    report_lines = []

    def _emit(msg: str):
        if progress_path:
            try:
                log_dir = os.path.dirname(progress_path)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                with open(progress_path, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            except Exception:
                pass
        report_lines.append(msg)

    def ok(m: str) -> str: 
        return f"OK : {m}"
    
    def err(m: str) -> str: 
        return f"ERREUR : {m}"
    
    def safe_encode(text: str) -> str:
        """Encode le texte pour éviter les problèmes d'affichage"""
        try:
            # Remplace les caractères accentués problématiques
            replacements = {
                'é': 'e', 'è': 'e', 'ê': 'e', 'ë': 'e',
                'à': 'a', 'â': 'a', 'ä': 'a',
                'ù': 'u', 'û': 'u', 'ü': 'u',
                'ô': 'o', 'ö': 'o',
                'î': 'i', 'ï': 'i',
                'ç': 'c'
            }
            for old, new in replacements.items():
                text = text.replace(old, new)
            return text
        except:
            return text
    
    def format_result(status: str, onnx_path: str, labels_path: str, report: str) -> str:
        return f"{status}|{onnx_path}|{labels_path}|{report}"

    # -------- init log --------
    if progress_path:
        try:
            log_dir = os.path.dirname(progress_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            with open(progress_path, "w", encoding="utf-8") as f:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"# Debut conversion ONNX — {ts}\n")
        except Exception:
            pass

    try:
        os.makedirs(out_dir, exist_ok=True)
        _emit(safe_encode(ok(f"Dossier de sortie pret : {out_dir}")))
    except Exception as e:
        _emit(safe_encode(err(f"Impossible de creer {out_dir} : {e}")))
        return format_result("ERROR", "NONE", "NONE", "\n".join(report_lines))

    # -------- noms de fichiers --------
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M')
    onnx_name = f"resnet_{timestamp}.onnx"
    labels_name = f"labels_{timestamp}.json"
    onnx_path = os.path.join(out_dir, onnx_name)
    labels_path = os.path.join(out_dir, labels_name)

    # -------- récupérer les labels --------
    try:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        ds = datasets.ImageFolder(data_dir, transform=transform)
        labels = ds.classes
        with open(labels_path, "w", encoding="utf-8") as f:
            json.dump(labels, f, ensure_ascii=False, indent=2)
        _emit(safe_encode(ok(f"Labels sauvegardes : {labels_path} ({labels})")))
    except Exception as e:
        _emit(safe_encode(err(f"Erreur recuperation labels : {e}")))
        return format_result("ERROR", "NONE", "NONE", "\n".join(report_lines))

    # -------- reconstruire modèle --------
    try:
        try:
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
        except Exception:
            model = models.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, len(labels))
        state = torch.load(model_pth, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        _emit(safe_encode(ok(f"Modele charge depuis {model_pth}")))
    except Exception as e:
        _emit(safe_encode(err(f"Erreur chargement modele : {e}")))
        return format_result("ERROR", "NONE", "NONE", "\n".join(report_lines))

    # -------- export ONNX --------
    try:
        dummy = torch.randn(1, 3, img_size, img_size)
        torch.onnx.export(
            model, dummy, onnx_path,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True
        )
        _emit(safe_encode(ok(f"Modele exporte en ONNX : {onnx_path}")))
    except Exception as e:
        _emit(safe_encode(err(f"Erreur export ONNX : {e}")))
        return format_result("ERROR", "NONE", "NONE", "\n".join(report_lines))

    # -------- vérification ONNX --------
    try:
        onnx_model = onnx.load(onnx_path)
        checker.check_model(onnx_model)
        onnx_model = shape_inference.infer_shapes(onnx_model)
        onnx.save(onnx_model, onnx_path)
        _emit(safe_encode(ok("Verification terminee, ONNX valide")))
    except Exception as e:
        _emit(safe_encode(err(f"Erreur verification ONNX : {e}")))
        return format_result("ERROR", "NONE", "NONE", "\n".join(report_lines))

    _emit(safe_encode(ok("👉 Conversion terminee avec succes")))
    return format_result("SUCCESS", onnx_path, labels_path, "\n".join(report_lines))

def parity_check(
    base_dir: Optional[str] = None,
    verif_dir: Optional[str] = None,
    models_dir: Optional[str] = None,
    export_dir: Optional[str] = None,
    img_size: int = 224,
    batch_size: int = 16,
    max_divergences_log: int = 20,
    # Surcharges facultatives (sinon auto-détection)
    pth_path: Optional[str] = None,
    onnx_path: Optional[str] = None,
    labels_path: Optional[str] = None,
    # Log temps réel
    progress_path: Optional[str] = None
) -> str:
    """
    Retourne une chaîne formatée avec toutes les informations :
    Format : "STATUS|REPORT_TXT|CSV_PATH|METRICS_JSON|REPORT"
    - STATUS : "SUCCESS" ou "ERROR"
    - REPORT_TXT : chemin vers le rapport .txt ou "NONE"
    - CSV_PATH : chemin vers le CSV des divergences ou "NONE"
    - METRICS_JSON : métriques au format JSON ou "NONE"
    - REPORT : rapport complet (peut contenir des \n)
    
    Exemple de retour :
    "SUCCESS|C:/export/parity_report_20250913_1430.txt|C:/export/parity_divergences_20250913_1430.csv|{\"acc_pt\":87.45,\"acc_onnx\":87.32}|OK : Modeles charges..."
    """

    # ---------------- utils log ----------------
    report_lines: List[str] = []

    def _emit(msg: str):
        if progress_path:
            try:
                d = os.path.dirname(progress_path)
                if d:
                    os.makedirs(d, exist_ok=True)
                with open(progress_path, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            except Exception:
                pass
        report_lines.append(msg)

    def ok(m: str) -> str: 
        return f"OK : {m}"
    
    def err(m: str) -> str: 
        return f"ERREUR : {m}"
    
    def safe_encode(text: str) -> str:
        """Encode le texte pour éviter les problèmes d'affichage"""
        try:
            # Remplace les caractères accentués problématiques
            replacements = {
                'é': 'e', 'è': 'e', 'ê': 'e', 'ë': 'e',
                'à': 'a', 'â': 'a', 'ä': 'a',
                'ù': 'u', 'û': 'u', 'ü': 'u',
                'ô': 'o', 'ö': 'o',
                'î': 'i', 'ï': 'i',
                'ç': 'c'
            }
            for old, new in replacements.items():
                text = text.replace(old, new)
            return text
        except:
            return text
    
    def format_result(status: str, report_txt: str, csv_path: str, metrics_json: str, report: str) -> str:
        return f"{status}|{report_txt}|{csv_path}|{metrics_json}|{report}"

    # init log (truncate)
    if progress_path:
        try:
            d = os.path.dirname(progress_path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(progress_path, "w", encoding="utf-8") as f:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"# Parity Check — {ts}\n")
        except Exception:
            pass

    # ---------------- chemins par défaut ----------------
    if base_dir:
        base_dir = os.path.normpath(base_dir)
    if not verif_dir:
        verif_dir = os.path.join(base_dir or "", "verification") if base_dir else None
    if not models_dir:
        models_dir = os.path.join(base_dir or "", "models") if base_dir else None
    if not export_dir:
        export_dir = os.path.join(base_dir or "", "export") if base_dir else None

    # ---------------- helpers ----------------
    def _find_latest(pattern: str) -> Optional[str]:
        files = glob.glob(pattern)
        if not files:
            return None
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return files[0]

    def _build_transform() -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def _softmax_np(x: np.ndarray) -> np.ndarray:
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x, dtype=np.float64)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    # ---------------- autodétection ----------------
    try:
        if not pth_path and models_dir:
            pth_path = _find_latest(os.path.join(models_dir, "resnet_*.pth"))
        if not onnx_path and export_dir:
            onnx_path = _find_latest(os.path.join(export_dir, "resnet_*.onnx"))
        if not labels_path and export_dir:
            labels_path = _find_latest(os.path.join(export_dir, "labels_*.json"))

        if not pth_path or not onnx_path:
            _emit(safe_encode(err("Impossible de trouver le .pth et/ou le .onnx. Fournis-les ou verifie models/export.")))
            return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))

        _emit(safe_encode(ok(f"PyTorch .pth : {pth_path}")))
        _emit(safe_encode(ok(f"ONNX .onnx  : {onnx_path}")))
        _emit(safe_encode(ok(f"labels.json : {labels_path if labels_path else '(sera reconstruit)'}")))
        _emit(safe_encode(ok(f"verification: {verif_dir}")))
    except Exception as e:
        _emit(safe_encode(err(f"Autodetection echouee : {e}")))
        return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))

    # ---------------- labels ----------------
    try:
        if labels_path and os.path.exists(labels_path):
            with open(labels_path, "r", encoding="utf-8") as f:
                labels = json.load(f)
        else:
            ds_tmp = datasets.ImageFolder(verif_dir)
            labels = ds_tmp.classes
        num_classes = len(labels)
        _emit(safe_encode(ok(f"{num_classes} classes detectees : {labels}")))
    except Exception as e:
        _emit(safe_encode(err(f"Chargement des labels impossible : {e}")))
        return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))

    # ---------------- dataset ----------------
    try:
        tfm = _build_transform()
        ds = datasets.ImageFolder(verif_dir, transform=tfm)
        if len(ds) == 0:
            _emit(safe_encode(err(f"Aucune image trouvee dans '{verif_dir}'")))
            return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
        _emit(safe_encode(ok(f"Dataset verification charge ({len(ds)} images, batch={batch_size})")))
    except Exception as e:
        _emit(safe_encode(err(f"Erreur chargement dataset : {e}")))
        return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))

    # ---------------- PyTorch model ----------------
    try:
        try:
            weights = models.ResNet18_Weights.DEFAULT
            pt = models.resnet18(weights=weights)
        except Exception:
            pt = models.resnet18(pretrained=True)
        pt.fc = nn.Linear(pt.fc.in_features, num_classes)
        pt.load_state_dict(torch.load(pth_path, map_location="cpu"))
        pt.eval()
        _emit(safe_encode(ok("Modele PyTorch reconstruit et charge")))
    except Exception as e:
        _emit(safe_encode(err(f"Chargement modele PyTorch echoue : {e}")))
        return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))

    # ---------------- ONNX session ----------------
    try:
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        _emit(safe_encode(ok("Session ONNX initialisee (CPUExecutionProvider)")))
    except Exception as e:
        _emit(safe_encode(err(f"Initialisation ONNX echouee : {e}")))
        return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))

    # ---------------- évaluation ----------------
    tot = 0
    correct_pt = 0
    correct_onnx = 0
    agree = 0
    abs_diffs: List[float] = []
    divergences: List[Dict[str, Any]] = []

    try:
        with torch.no_grad():
            processed = 0
            for xb, yb in loader:
                # PT
                logits_pt = pt(xb).detach().cpu().numpy()
                prob_pt = _softmax_np(logits_pt)
                pred_pt = prob_pt.argmax(1)

                # ONNX
                logits_onnx = sess.run(["logits"], {"input": xb.numpy()})[0]
                prob_onnx = _softmax_np(logits_onnx)
                pred_onnx = prob_onnx.argmax(1)

                bs = xb.size(0)
                tot += bs
                yb_np = yb.numpy()

                correct_pt   += int((pred_pt   == yb_np).sum())
                correct_onnx += int((pred_onnx == yb_np).sum())
                agree        += int((pred_pt   == pred_onnx).sum())
                abs_diffs.append(float(np.abs(prob_pt - prob_onnx).mean()))

                # divergences (échantillon)
                base_idx = tot - bs
                for i in range(bs):
                    if pred_pt[i] != pred_onnx[i] and len(divergences) < max_divergences_log:
                        img_path, _ = ds.samples[base_idx + i]
                        divergences.append({
                            "image": img_path,
                            "pt_label": labels[pred_pt[i]] if pred_pt[i] < num_classes else str(pred_pt[i]),
                            "pt_conf": float(prob_pt[i].max()),
                            "onnx_label": labels[pred_onnx[i]] if pred_onnx[i] < num_classes else str(pred_onnx[i]),
                            "onnx_conf": float(prob_onnx[i].max())
                        })

                processed += bs
                if processed % (batch_size * 5) == 0:
                    _emit(f"   · {processed}/{len(ds)} images traitees")

        acc_pt = 100.0 * correct_pt / tot if tot else 0.0
        acc_onnx = 100.0 * correct_onnx / tot if tot else 0.0
        top1_agree = 100.0 * agree / tot if tot else 0.0
        mean_abs_diff = float(np.mean(abs_diffs)) if abs_diffs else 0.0

        _emit(safe_encode(ok(f"Accuracy PyTorch : {acc_pt:.2f}%")))
        _emit(safe_encode(ok(f"Accuracy ONNX    : {acc_onnx:.2f}%")))
        _emit(safe_encode(ok(f"Concordance Top-1 PT vs ONNX : {top1_agree:.2f}%")))
        _emit(safe_encode(ok(f"Moyenne |Delta probas| : {mean_abs_diff:.3e}")))

    except Exception as e:
        _emit(safe_encode(err(f"Erreur pendant l'evaluation : {e}")))
        return format_result("ERROR", "NONE", "NONE", "NONE", "\n".join(report_lines))

    # ---------------- rapport & CSV ----------------
    try:
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M')
        if not export_dir:
            _emit(safe_encode(err("Pas de dossier export defini")))
            # Retourner au moins les métriques
            metrics = {
                "acc_pt": acc_pt,
                "acc_onnx": acc_onnx,
                "top1_agree": top1_agree,
                "mean_abs_diff": mean_abs_diff,
                "total": tot,
                "divergences_count": len(divergences)
            }
            metrics_json = json.dumps(metrics, separators=(',', ':'))
            return format_result("SUCCESS", "NONE", "NONE", metrics_json, "\n".join(report_lines))

        os.makedirs(export_dir, exist_ok=True)
        report_txt = os.path.join(export_dir, f"parity_report_{timestamp}.txt")
        diverg_csv = os.path.join(export_dir, f"parity_divergences_{timestamp}.csv") if divergences else None

        with open(report_txt, "w", encoding="utf-8") as f:
            f.write("=== Parity Report PyTorch vs ONNX ===\n")
            f.write(f"Date: {timestamp}\n")
            f.write(f"PyTorch .pth : {pth_path}\n")
            f.write(f"ONNX .onnx  : {onnx_path}\n")
            f.write(f"labels.json : {labels_path if labels_path else '(reconstruit)'}\n")
            f.write(f"verification: {verif_dir}\n\n")
            f.write(f"Accuracy PyTorch : {acc_pt:.4f}%\n")
            f.write(f"Accuracy ONNX    : {acc_onnx:.4f}%\n")
            f.write(f"Top-1 agreement  : {top1_agree:.4f}%\n")
            f.write(f"Mean |Delta probas|  : {mean_abs_diff:.6e}\n")
            if divergences:
                f.write(f"\nDivergences listees: {len(divergences)} (voir CSV)\n")

        if divergences and diverg_csv:
            with open(diverg_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["image", "pt_label", "pt_conf", "onnx_label", "onnx_conf"])
                w.writeheader()
                w.writerows(divergences)

        _emit(safe_encode(ok(f"Rapport sauvegarde : {report_txt}")))
        if diverg_csv:
            _emit(safe_encode(ok(f"CSV divergences   : {diverg_csv}")))

        metrics = {
            "acc_pt": acc_pt,
            "acc_onnx": acc_onnx,
            "top1_agree": top1_agree,
            "mean_abs_diff": mean_abs_diff,
            "total": tot,
            "divergences_count": len(divergences)
        }
        metrics_json = json.dumps(metrics, separators=(',', ':'))

        return format_result("SUCCESS", report_txt, (diverg_csv if divergences else "NONE"), metrics_json, "\n".join(report_lines))

    except Exception as e:
        _emit(safe_encode(err(f"Erreur sauvegarde rapport : {e}")))
        metrics = {
            "acc_pt": acc_pt,
            "acc_onnx": acc_onnx,
            "top1_agree": top1_agree,
            "mean_abs_diff": mean_abs_diff,
            "total": tot,
            "divergences_count": len(divergences)
        }
        metrics_json = json.dumps(metrics, separators=(',', ':'))
        return format_result("ERROR", "NONE", "NONE", metrics_json, "\n".join(report_lines))