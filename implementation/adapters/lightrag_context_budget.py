"""Apply the final source budget AFTER native graph/vector chunk selection."""
import json
def install(operate):
 original=operate._build_context_str
 async def bounded_context(*args,**kwargs):
  native_context,data=await original(*args,**kwargs)
  if not native_context:return native_context,data
  chunks=data.get('data',{}).get('chunks',[])
  if len(chunks)>5:raise ValueError('Native final chunk selection exceeds the frozen five-source budget')
  tracking=kwargs.get('chunk_tracking') or {}
  final_context='Original source evidence documents:\n'+json.dumps(chunks,ensure_ascii=False)
  data.setdefault('metadata',{})['final_source_budget']={'stage':'After native mixed graph/vector search, graph-based chunk discovery, round-robin merge, and native chunk selection; before answer generation','native_graph_entities':len(data.get('data',{}).get('entities',[])),'native_graph_relationships':len(data.get('data',{}).get('relationships',[])),'native_context':native_context,'generation_context':final_context,'chunk_tracking':{c['chunk_id']:tracking.get(c['chunk_id'],{}) for c in chunks}}
  if not chunks:
   data['status']='failure';data['message']='No original source chunks survived the final budget.'
   return '',data
  return final_context,data
 operate._build_context_str=bounded_context
 return original
