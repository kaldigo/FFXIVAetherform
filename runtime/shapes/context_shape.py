import json,sys
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig'))
HOME=LAB=Path(request['cache'])
ENGINE=Path(request['engine'])
