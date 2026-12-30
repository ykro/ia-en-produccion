# IA en Producción · Retos y Skills (por potenzIA)

Repositorio práctico del hub **IA en Producción** ([iaenproduccion.web.app](https://iaenproduccion.web.app)).

Aquí solo vive el material que necesitas para practicar en tu máquina y auditar tus proyectos con agentes de código:

- `retos/<area>/` — Solución de referencia ejecutable en local, sin uso de nube, con `README.md`, `Dockerfile`, `docker-compose.yml` y tests con `pytest`.
- `skills/<area>/SKILL.md` — Archivo de auditoría verificable para darle a tu agente de código después de resolver cada reto por tu cuenta.

## Áreas disponibles

| Área | Reto práctico | Skill para tu agente |
|---|---|---|
| Infraestructura General | [`retos/infraestructura-general/`](retos/infraestructura-general/) | [`skills/infraestructura-general/SKILL.md`](skills/infraestructura-general/SKILL.md) |
| Cómo funcionan los LLMs | [`retos/como-funcionan-los-llms/`](retos/como-funcionan-los-llms/) | [`skills/como-funcionan-los-llms/SKILL.md`](skills/como-funcionan-los-llms/SKILL.md) |

*(Las siguientes áreas se irán sumando aquí junto con sus pruebas automáticas en CI.)*

## Cómo empezar con Infraestructura General

```bash
git clone https://github.com/ykro/ia-en-produccion.git
cd ia-en-produccion/retos/infraestructura-general
cp -n .env.example .env
docker compose up --build -d --wait
```

Sigue las instrucciones completas de pruebas, caída/recovery de Postgres y rollback en [`retos/infraestructura-general/README.md`](retos/infraestructura-general/README.md).

## Cómo usar un `SKILL.md` con tu agente

Copia la carpeta del skill dentro del directorio de skills de tu agente conservando el nombre de la carpeta (para que coincida con el campo `name`):

```bash
# Ejemplo para .agents/skills (también aplica a .claude/skills o .cursor/skills)
mkdir -p .agents/skills/infraestructura-general
cp skills/infraestructura-general/SKILL.md .agents/skills/infraestructura-general/SKILL.md
```
