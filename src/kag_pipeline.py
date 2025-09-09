"""Knowledge-Augmented Generation (KAG) Pipeline with KUZU"""

import os
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import kuzu
from config.settings import settings


@dataclass
class Entity:
    """Knowledge graph entity"""

    id: str
    label: str
    properties: Dict[str, Any]


@dataclass
class Relationship:
    """Knowledge graph relationship"""

    id: str
    start_node: str
    end_node: str
    type: str
    properties: Dict[str, Any]


@dataclass
class QueryResult:
    """Knowledge graph query result"""

    entities: List[Entity]
    relationships: List[Relationship]
    raw_result: Dict[str, Any]


class KUZUManager:
    """KUZU knowledge graph database manager"""

    def __init__(self, database_path: str = None):
        # KUZU erwartet eine Datei, kein Verzeichnis
        if database_path:
            if database_path.endswith("/"):
                database_path = database_path[:-1]
            self.database_path = database_path + ".db"
        else:
            self.database_path = (
                str(settings.DATA_DIR / settings.KUZU_DATABASE_PATH) + ".db"
            )

        self._ensure_database_directory()
        self.db = kuzu.Database(self.database_path)
        self.conn = kuzu.Connection(self.db)
        self._setup_schema()

    def _ensure_database_directory(self):
        """Ensure database directory exists"""
        db_dir = os.path.dirname(self.database_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

    def _setup_schema(self):
        """Setup knowledge graph schema"""
        try:
            # Check if Document table exists
            try:
                result = self.conn.execute(
                    "MATCH (d:Document) RETURN count(d) as count"
                )
                # Wenn die Abfrage erfolgreich ist, existieren bereits Tabellen
                # Check if we get any results
                for row in result:
                    if row[0] > 0:
                        print("KUZU schema already exists")
                        return
            except:
                # Document table doesn't exist, create all tables
                pass

            # Create Document node table
            self.conn.execute("""
                CREATE NODE TABLE Document(
                    id STRING PRIMARY KEY,
                    title STRING,
                    content STRING,
                    file_type STRING,
                    created_time TIMESTAMP,
                    source_file STRING
                )
            """)

            # Create Entity node table
            self.conn.execute("""
                CREATE NODE TABLE Entity(
                    id STRING PRIMARY KEY,
                    label STRING,
                    name STRING,
                    description STRING,
                    properties STRING
                )
            """)

            # Create Relationship table
            self.conn.execute("""
                CREATE REL TABLE CONTAINS(
                    FROM Document TO Entity,
                    relation_type STRING,
                    weight FLOAT
                )
            """)

            # Create Concept node table for domain knowledge
            self.conn.execute("""
                CREATE NODE TABLE Concept(
                    id STRING PRIMARY KEY,
                    name STRING,
                    category STRING,
                    definition STRING,
                    properties STRING
                )
            """)

            # Create RELATES relationship table
            self.conn.execute("""
                CREATE REL TABLE RELATES(
                    FROM Entity TO Concept,
                    relation_type STRING,
                    confidence FLOAT
                )
            """)

            print("KUZU schema setup completed")

        except Exception as e:
            raise Exception(f"Error setting up KUZU schema: {e}")

    def add_document(
        self, doc_id: str, title: str, content: str, file_type: str, source_file: str
    ) -> bool:
        """Add document to knowledge graph"""
        try:
            import datetime

            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            self.conn.execute(
                """
                CREATE (:Document {
                    id: $id,
                    title: $title,
                    content: $content,
                    file_type: $file_type,
                    created_time: timestamp($created_time),
                    source_file: $source_file
                })
            """,
                {
                    "id": doc_id,
                    "title": title,
                    "content": content,
                    "file_type": file_type,
                    "created_time": current_time,
                    "source_file": source_file,
                },
            )
            return True
        except Exception as e:
            raise Exception(f"Error adding document: {e}")

    def add_entity(
        self,
        entity_id: str,
        label: str,
        name: str,
        description: str = None,
        properties: Dict[str, Any] = None,
    ) -> bool:
        """Add entity to knowledge graph"""
        try:
            properties_json = json.dumps(properties or {})

            self.conn.execute(
                """
                CREATE (:Entity {
                    id: $id,
                    label: $label,
                    name: $name,
                    description: $description,
                    properties: $properties
                })
            """,
                {
                    "id": entity_id,
                    "label": label,
                    "name": name,
                    "description": description,
                    "properties": properties_json,
                },
            )
            return True
        except Exception as e:
            raise Exception(f"Error adding entity: {e}")

    def add_relationship(
        self,
        rel_id: str,
        start_node: str,
        end_node: str,
        rel_type: str,
        weight: float = 1.0,
        properties: Dict[str, Any] = None,
    ) -> bool:
        """Add relationship to knowledge graph"""
        try:
            # First check if nodes exist
            check_start = self.conn.execute(
                "MATCH (n) WHERE n.id = $id RETURN count(n) as count",
                {"id": start_node},
            )
            check_end = self.conn.execute(
                "MATCH (n) WHERE n.id = $id RETURN count(n) as count", {"id": end_node}
            )

            # Extract results properly - KUZU returns a QueryResult object that needs to be iterated
            start_count = 0
            for row in check_start:
                start_count = row[0]
                break

            end_count = 0
            for row in check_end:
                end_count = row[0]
                break

            if start_count == 0 or end_count == 0:
                raise Exception(
                    f"Start node exists: {start_count}, End node exists: {end_count}"
                )

            self.conn.execute(
                """
                MATCH (start_node), (end_node)
                WHERE start_node.id = $start_id AND end_node.id = $end_id
                CREATE (start_node)-[:CONTAINS {
                    relation_type: $rel_type,
                    weight: $weight
                }]->(end_node)
            """,
                {
                    "start_id": start_node,
                    "end_id": end_node,
                    "rel_type": rel_type,
                    "weight": weight,
                },
            )
            return True
        except Exception as e:
            raise Exception(f"Error adding relationship: {e}")

    def add_concept(
        self,
        concept_id: str,
        name: str,
        category: str,
        definition: str,
        properties: Dict[str, Any] = None,
    ) -> bool:
        """Add concept to knowledge graph"""
        try:
            properties_json = json.dumps(properties or {})

            self.conn.execute(
                """
                CREATE (:Concept {
                    id: $id,
                    name: $name,
                    category: $category,
                    definition: $definition,
                    properties: $properties
                })
            """,
                {
                    "id": concept_id,
                    "name": name,
                    "category": category,
                    "definition": definition,
                    "properties": properties_json,
                },
            )
            return True
        except Exception as e:
            raise Exception(f"Error adding concept: {e}")

    def query_entities(self, label: str = None, name: str = None) -> List[Entity]:
        """Query entities"""
        try:
            if label and name:
                result = self.conn.execute(
                    """
                    MATCH (e:Entity)
                    WHERE e.label = $label AND e.name CONTAINS $name
                    RETURN e
                """,
                    {"label": label, "name": name},
                )
            elif label:
                result = self.conn.execute(
                    """
                    MATCH (e:Entity)
                    WHERE e.label = $label
                    RETURN e
                """,
                    {"label": label},
                )
            elif name:
                result = self.conn.execute(
                    """
                    MATCH (e:Entity)
                    WHERE e.name CONTAINS $name
                    RETURN e
                """,
                    {"name": name},
                )
            else:
                result = self.conn.execute("MATCH (e:Entity) RETURN e")

            entities = []
            for row in result:
                node = row[0]
                entity = Entity(
                    id=node["id"],
                    label=node["label"],
                    properties=json.loads(node.get("properties", "{}")),
                )
                entities.append(entity)

            return entities

        except Exception as e:
            raise Exception(f"Error querying entities: {e}")

    def query_relationships(
        self, entity_id: str, rel_type: str = None
    ) -> List[Relationship]:
        """Query relationships for an entity"""
        try:
            if rel_type:
                result = self.conn.execute(
                    """
                    MATCH (a)-[r]->(b)
                    WHERE a.id = $entity_id AND r.relation_type = $rel_type
                    RETURN r, b
                """,
                    {"entity_id": entity_id, "rel_type": rel_type},
                )
            else:
                result = self.conn.execute(
                    """
                    MATCH (a)-[r]->(b)
                    WHERE a.id = $entity_id
                    RETURN r, b
                """,
                    {"entity_id": entity_id},
                )

            relationships = []
            for row in result:
                rel = row[0]
                end_node = row[1]

                relationship = Relationship(
                    id=f"{entity_id}_to_{end_node['id']}",
                    start_node=entity_id,
                    end_node=end_node["id"],
                    type=rel["relation_type"],
                    properties=json.loads(rel.get("properties", "{}")),
                )
                relationships.append(relationship)

            return relationships

        except Exception as e:
            raise Exception(f"Error querying relationships: {e}")

    def find_path(
        self, start_entity: str, end_entity: str, max_hops: int = 3
    ) -> List[List[str]]:
        """Find path between two entities"""
        try:
            result = self.conn.execute(
                """
                MATCH path = (a)-[*1..$max_hops]->(b)
                WHERE a.id = $start_id AND b.id = $end_id
                RETURN [node in nodes(path) | node.id] as path
            """,
                {"start_id": start_entity, "end_id": end_entity, "max_hops": max_hops},
            )

            paths = []
            for row in result:
                paths.append(row[0])

            return paths

        except Exception as e:
            raise Exception(f"Error finding path: {e}")

    def get_document_entities(self, document_id: str) -> List[Entity]:
        """Get entities mentioned in a document"""
        try:
            result = self.conn.execute(
                """
                MATCH (d:Document)-[:CONTAINS]->(e:Entity)
                WHERE d.id = $doc_id
                RETURN e
            """,
                {"doc_id": document_id},
            )

            entities = []
            for row in result:
                node = row[0]
                entity = Entity(
                    id=node["id"],
                    label=node["label"],
                    properties=json.loads(node.get("properties", "{}")),
                )
                entities.append(entity)

            return entities

        except Exception as e:
            raise Exception(f"Error getting document entities: {e}")

    def get_related_entities(
        self, entity_id: str, rel_type: str = None
    ) -> List[Entity]:
        """Get entities related to a given entity"""
        try:
            if rel_type:
                result = self.conn.execute(
                    """
                    MATCH (e)-[:CONTAINS]->(related:Entity)
                    WHERE e.id = $entity_id AND CONTAINS(related.label, $rel_type)
                    RETURN related
                """,
                    {"entity_id": entity_id, "rel_type": rel_type},
                )
            else:
                result = self.conn.execute(
                    """
                    MATCH (e)-[:CONTAINS]->(related:Entity)
                    WHERE e.id = $entity_id
                    RETURN related
                """,
                    {"entity_id": entity_id},
                )

            entities = []
            for row in result:
                node = row[0]
                entity = Entity(
                    id=node["id"],
                    label=node["label"],
                    properties=json.loads(node.get("properties", "{}")),
                )
                entities.append(entity)

            return entities

        except Exception as e:
            raise Exception(f"Error getting related entities: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get knowledge graph statistics"""
        try:
            stats = {}

            # Count nodes
            doc_count = self.conn.execute("MATCH (d:Document) RETURN count(d) as count")
            stats["documents"] = 0
            for row in doc_count:
                stats["documents"] = row[0]
                break

            entity_count = self.conn.execute(
                "MATCH (e:Entity) RETURN count(e) as count"
            )
            stats["entities"] = 0
            for row in entity_count:
                stats["entities"] = row[0]
                break

            concept_count = self.conn.execute(
                "MATCH (c:Concept) RETURN count(c) as count"
            )
            stats["concepts"] = 0
            for row in concept_count:
                stats["concepts"] = row[0]
                break

            # Count relationships
            rel_count = self.conn.execute("MATCH ()-[]->() RETURN count(*) as count")
            stats["relationships"] = 0
            for row in rel_count:
                stats["relationships"] = row[0]
                break

            return stats

        except Exception as e:
            raise Exception(f"Error getting statistics: {e}")

    def clear_database(self) -> bool:
        """Clear all data from database"""
        try:
            # Drop all tables
            self.conn.execute("DROP ALL")
            # Recreate schema
            self._setup_schema()
            return True
        except Exception as e:
            raise Exception(f"Error clearing database: {e}")

    def close(self):
        """Close database connection"""
        if hasattr(self, "conn"):
            self.conn.close()


class KAGPipeline:
    """Knowledge-Augmented Generation Pipeline"""

    def __init__(self, kuzu_manager: KUZUManager = None):
        self.kuzu_manager = kuzu_manager or KUZUManager()

    def extract_entities_from_text(self, text: str, doc_id: str) -> List[Entity]:
        """Extract entities from text (simplified implementation)"""
        # This is a simplified entity extraction
        # In a real implementation, you would use NER models

        entities = []

        # Simple keyword-based extraction
        keywords = {
            "PERSON": ["person", "people", "user", "customer", "client"],
            "ORGANIZATION": ["company", "organization", "firm", "business"],
            "PRODUCT": ["product", "service", "tool", "software"],
            "TECHNOLOGY": ["technology", "system", "platform", "application"],
            "LOCATION": ["location", "place", "city", "country"],
        }

        text_lower = text.lower()

        for label, terms in keywords.items():
            for term in terms:
                if term in text_lower:
                    entity_id = f"{doc_id}_{label}_{term}"
                    entity = Entity(
                        id=entity_id,
                        label=label,
                        properties={"term": term, "found_in_text": True},
                    )
                    entities.append(entity)

        return entities

    def build_knowledge_graph(self, documents: List[Dict[str, Any]]) -> bool:
        """Build knowledge graph from documents"""
        try:
            for doc in documents:
                doc_id = doc.get("id", f"doc_{len(documents)}")
                content = doc.get("content", "")
                title = doc.get("title", "Untitled")
                file_type = doc.get("file_type", "unknown")
                source_file = doc.get("source_file", "unknown")

                # Add document to graph
                self.kuzu_manager.add_document(
                    doc_id, title, content, file_type, source_file
                )

                # Extract entities
                entities = self.extract_entities_from_text(content, doc_id)

                # Add entities to graph
                for entity in entities:
                    self.kuzu_manager.add_entity(
                        entity.id,
                        entity.label,
                        entity.label,
                        properties=entity.properties,
                    )

                    # Create relationship between document and entity
                    rel_id = f"{doc_id}_contains_{entity.id}"
                    self.kuzu_manager.add_relationship(
                        rel_id, doc_id, entity.id, "CONTAINS", weight=1.0
                    )

            return True

        except Exception as e:
            raise Exception(f"Error building knowledge graph: {e}")

    def query_knowledge(self, query: str, max_results: int = 10) -> QueryResult:
        """Query knowledge graph"""
        try:
            # Search for entities matching query
            entities = self.kuzu_manager.query_entities(name=query)

            # Get related entities
            related_entities = []
            for entity in entities:
                related = self.kuzu_manager.get_related_entities(entity.id)
                related_entities.extend(related)

            # Remove duplicates
            all_entities = list(set(entities + related_entities))

            # Limit results
            all_entities = all_entities[:max_results]

            return QueryResult(
                entities=all_entities,
                relationships=[],
                raw_result={"query": query, "results": len(all_entities)},
            )

        except Exception as e:
            raise Exception(f"Error querying knowledge: {e}")

    def get_knowledge_context(self, query: str, max_entities: int = 5) -> str:
        """Get knowledge context for a query"""
        try:
            result = self.query_knowledge(query, max_entities)

            if not result.entities:
                return "No relevant knowledge found."

            # Format knowledge context
            context_parts = []
            for entity in result.entities:
                context_part = f"""[Entity: {entity.label}]
ID: {entity.id}
Properties: {json.dumps(entity.properties, indent=2)}"""
                context_parts.append(context_part)

            return "\n\n---\n\n".join(context_parts)

        except Exception as e:
            return f"Error retrieving knowledge context: {e}"

    def find_connections(self, entity1: str, entity2: str) -> List[List[str]]:
        """Find connections between entities"""
        try:
            return self.kuzu_manager.find_path(entity1, entity2)
        except Exception as e:
            raise Exception(f"Error finding connections: {e}")

    def get_knowledge_statistics(self) -> Dict[str, Any]:
        """Get knowledge graph statistics"""
        try:
            return self.kuzu_manager.get_statistics()
        except Exception as e:
            raise Exception(f"Error getting statistics: {e}")

    def clear_knowledge(self) -> bool:
        """Clear all knowledge data"""
        try:
            return self.kuzu_manager.clear_database()
        except Exception as e:
            raise Exception(f"Error clearing knowledge: {e}")

    def close(self):
        """Close connections"""
        self.kuzu_manager.close()
